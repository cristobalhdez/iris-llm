#include "vk.hpp"
#include <fstream>
#include <algorithm>
#include <cassert>
#include <cstdlib>

namespace iris {

// Locate the HOST_VISIBLE|HOST_COHERENT|HOST_CACHED memtype for opt-in cached
// readback paths (shared by IRIS_READBACK_CACHED and IRIS_LOGITS_CACHED).
// Prefers a heap with remaining budget; otherwise falls back to the first
// advertised cached memtype.
static uint32_t find_cached_memtype(const VkPhysicalDeviceMemoryProperties& mp,
                                    const uint64_t* heap_budget, const uint64_t* heap_used) {
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    uint32_t chosen = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const auto& mt = mp.memoryTypes[i];
        if ((mt.propertyFlags & want) != want) continue;
        uint32_t h = mt.heapIndex;
        if (h < VK_MAX_MEMORY_HEAPS && heap_budget[h] > heap_used[h]) { chosen = i; break; }
        if (chosen == UINT32_MAX) chosen = i;
    }
    return chosen;
}

void VkCtx::init(bool verbose) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "iris-llm";
    app.applicationVersion = 1;
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    // Try without layers; standard RADV works.
    VkResult r = vkCreateInstance(&ici, nullptr, &instance);
    if (r != VK_SUCCESS) vk_check(r, "vkCreateInstance");

    uint32_t count = 0;
    vk_check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "vkEnumeratePhysicalDevices(count)");
    if (count == 0) throw std::runtime_error("no Vulkan physical devices");
    std::vector<VkPhysicalDevice> devs(count);
    vk_check(vkEnumeratePhysicalDevices(instance, &count, devs.data()), "vkEnumeratePhysicalDevices");

    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    for (auto d : devs) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(d, &p);
        bool is_amd_780m = (p.vendorID == 0x1002 && p.deviceID == 0x15bf);
        std::string name = p.deviceName;
        if (verbose) {
            std::fprintf(stderr, "  vulkan device: %s vendor=0x%x device=0x%x type=%d api=%u.%u.%u\n",
                         name.c_str(), p.vendorID, p.deviceID, (int)p.deviceType,
                         VK_VERSION_MAJOR(p.apiVersion), VK_VERSION_MINOR(p.apiVersion), VK_VERSION_PATCH(p.apiVersion));
        }
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
        if (name.find("llvmpipe") != std::string::npos) continue;
        if (is_amd_780m && name.find("RADV") != std::string::npos) chosen = d;
    }
    if (chosen == VK_NULL_HANDLE)
        throw std::runtime_error("required AMD Radeon 780M (RADV PHOENIX, 0x1002:0x15bf) Vulkan device not found; refusing to run on llvmpipe");
    phys = chosen;
    vkGetPhysicalDeviceProperties(phys, &props);

    // Device extensions (enumerate once before optional extension queries).
    uint32_t ext_count = 0;
    vk_check(vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, nullptr), "vkEnumerateDeviceExtensionProperties(count)");
    std::vector<VkExtensionProperties> dexts(ext_count);
    vk_check(vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, dexts.data()), "vkEnumerateDeviceExtensionProperties");
    auto has_ext = [&](const char* n) {
        for (auto& e : dexts) if (std::strcmp(e.extensionName, n) == 0) return true;
        return false;
    };
    const bool has_mem_budget = has_ext("VK_EXT_memory_budget");
    const bool has_coopmat = has_ext("VK_KHR_cooperative_matrix");
    {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
        budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 mp2{};
        mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        if (has_mem_budget) mp2.pNext = &budget;
        vkGetPhysicalDeviceMemoryProperties2(phys, &mp2);
        memprops = mp2.memoryProperties;
        for (uint32_t i = 0; i < memprops.memoryHeapCount; ++i) {
            heap_budget[i] = (has_mem_budget && budget.heapBudget[i]) ? budget.heapBudget[i] : memprops.memoryHeaps[i].size;
            heap_used_ours[i] = 0;
        }
    }

    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcount, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qcount);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcount, qf.data());
    qfam = UINT32_MAX;
    for (uint32_t i = 0; i < qcount; ++i) {
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    }
    if (qfam == UINT32_MAX) throw std::runtime_error("no compute queue family");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkPhysicalDeviceFeatures feats{};
    vkGetPhysicalDeviceFeatures(phys, &feats);
    if (!feats.shaderFloat64) throw std::runtime_error("shaderFloat64 is required (for llama.cpp-compatible fp32 rounding) but not supported");
    feats.shaderFloat64 = VK_TRUE;

    // Query feature support via Vulkan 1.3 core feature struct (shaderIntegerDotProduct is core
    // in 1.3) and the KHR cooperative matrix feature struct.
    VkPhysicalDeviceVulkan13Features v13q{};
    v13q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmfq{};
    cmfq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &v13q;
    v13q.pNext = &cmfq;
    vkGetPhysicalDeviceFeatures2(phys, &f2);
    feat_int_dot = v13q.shaderIntegerDotProduct == VK_TRUE;
    feat_coopmat = has_coopmat && cmfq.cooperativeMatrix == VK_TRUE;
    feat_subgroup_size_control = v13q.subgroupSizeControl == VK_TRUE && v13q.computeFullSubgroups == VK_TRUE;
    {
        VkPhysicalDeviceSubgroupSizeControlProperties sp{};
        sp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &sp;
        vkGetPhysicalDeviceProperties2(phys, &p2);
        subgroup_min = sp.minSubgroupSize;
        subgroup_max = sp.maxSubgroupSize;
    }

    // Enable only the features we actually use.
    VkPhysicalDeviceVulkan13Features v13{};
    v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{};
    cmf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    void* pnext = nullptr;
    if (feat_coopmat) {
        cmf.cooperativeMatrix = VK_TRUE;
        pnext = &cmf;
    }
    bool any_v13 = false;
    if (feat_int_dot) { v13.shaderIntegerDotProduct = VK_TRUE; any_v13 = true; }
    if (feat_subgroup_size_control) { v13.subgroupSizeControl = VK_TRUE; v13.computeFullSubgroups = VK_TRUE; any_v13 = true; }
    if (any_v13) {
        v13.pNext = pnext;
        pnext = &v13;
    }
    std::vector<const char*> dext_names;
    if (feat_coopmat) dext_names.push_back("VK_KHR_cooperative_matrix");
    if (has_mem_budget) dext_names.push_back("VK_EXT_memory_budget");

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = pnext;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = &feats;
    dci.enabledExtensionCount = (uint32_t)dext_names.size();
    dci.ppEnabledExtensionNames = dext_names.empty() ? nullptr : dext_names.data();
    vk_check(vkCreateDevice(phys, &dci, nullptr, &dev), "vkCreateDevice");
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    profiling = std::getenv("IRIS_PROFILE") != nullptr;
    {
        // Opt-in IRIS_READBACK_CACHED=1: host_required (CPU-readback) buffers
        // prefer HOST_VISIBLE|HOST_COHERENT|HOST_CACHED (cached heap) instead of
        // the legacy DEVICE_LOCAL WC heap, avoiding slow 1 MiB readbacks.
        const char* e = std::getenv("IRIS_READBACK_CACHED");
        readback_cached = e && e[0] != '\0' && e[0] != '0';
        if (readback_cached) {
            uint32_t chosen = find_cached_memtype(memprops, heap_budget, heap_used_ours);
            if (chosen == UINT32_MAX) {
                std::fprintf(stderr, "  readback: IRIS_READBACK_CACHED=1 (no HOST_VISIBLE|HOST_COHERENT|HOST_CACHED memtype advertised; host_required buffers use legacy fallback)\n");
            } else {
                const auto& mt = memprops.memoryTypes[chosen];
                std::fprintf(stderr, "  readback: IRIS_READBACK_CACHED=1 enabled -> host_required buffers prefer memtype[%u] flags=0x%x heap=%u HOST_VISIBLE HOST_COHERENT HOST_CACHED\n",
                             chosen, mt.propertyFlags, mt.heapIndex);
            }
        }
    }
    {
        // Opt-in IRIS_LOGITS_CACHED=1: scope HOST_CACHED placement strictly to
        // CPU-readback buffers explicitly flagged prefer_cached (b_logits and
        // b_argmax). Weights, KV caches, and activations keep DEVICE_LOCAL.
        const char* e = std::getenv("IRIS_LOGITS_CACHED");
        logits_cached = e && e[0] != '\0' && e[0] != '0';
        if (logits_cached) {
            uint32_t chosen = find_cached_memtype(memprops, heap_budget, heap_used_ours);
            if (chosen == UINT32_MAX) {
                std::fprintf(stderr, "  logits_cached: IRIS_LOGITS_CACHED=1 (no HOST_VISIBLE|HOST_COHERENT|HOST_CACHED memtype advertised; b_logits/b_argmax use legacy fallback)\n");
            } else {
                const auto& mt = memprops.memoryTypes[chosen];
                std::fprintf(stderr, "  logits_cached: IRIS_LOGITS_CACHED=1 enabled -> ONLY b_logits/b_argmax prefer memtype[%u] flags=0x%x heap=%u HOST_VISIBLE HOST_COHERENT HOST_CACHED; all other buffers use default placement\n",
                             chosen, mt.propertyFlags, mt.heapIndex);
            }
        }
    }
    if (profiling) {
        timestamp_period_ns = props.limits.timestampPeriod;
        if (timestamp_period_ns <= 0.0 || !props.limits.timestampComputeAndGraphics) {
            std::fprintf(stderr, "  profile: timestamps unavailable on this device; profiling disabled\n");
            profiling = false;
        } else {
            qpool_cap = 65536;
            VkQueryPoolCreateInfo qi{};
            qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qi.queryCount = qpool_cap;
            if (vkCreateQueryPool(dev, &qi, nullptr, &qpool) != VK_SUCCESS) {
                std::fprintf(stderr, "  profile: vkCreateQueryPool failed; profiling disabled\n");
                qpool = VK_NULL_HANDLE;
                profiling = false;
            }
        }
    }

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qfam;
    vk_check(vkCreateCommandPool(dev, &cpci, nullptr, &cmdpool), "vkCreateCommandPool");

    if (verbose) {
        std::fprintf(stderr, "  using Vulkan device: %s (api %u.%u.%u, maxAllocations=%u) int_dot=%d coopmat=%d subgroup=%u-%u subctl=%d profiling=%d\n",
                     props.deviceName, VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion),
                     VK_VERSION_PATCH(props.apiVersion),
                     props.limits.maxMemoryAllocationCount, (int)feat_int_dot, (int)feat_coopmat, subgroup_min, subgroup_max, (int)feat_subgroup_size_control, (int)profiling);
        for (uint32_t i = 0; i < memprops.memoryTypeCount; ++i) {
            auto& mt = memprops.memoryTypes[i];
            std::fprintf(stderr, "  memtype[%u]: flags=0x%x heap=%u%s%s%s%s\n", i, mt.propertyFlags, mt.heapIndex,
                         (mt.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? " DEVICE_LOCAL" : "",
                         (mt.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? " HOST_VISIBLE" : "",
                         (mt.propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? " HOST_COHERENT" : "",
                         (mt.propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? " HOST_CACHED" : "");
        }
    }
}

VkCtx::~VkCtx() {
    if (profiling) dump_profile(stderr);
    shutdown();
}

void VkCtx::shutdown() {
    if (dev) {
        vkDeviceWaitIdle(dev);
        if (qpool) { vkDestroyQueryPool(dev, qpool, nullptr); qpool = VK_NULL_HANDLE; }
        if (cmdpool) { vkDestroyCommandPool(dev, cmdpool, nullptr); cmdpool = VK_NULL_HANDLE; }
        vkDestroyDevice(dev, nullptr);
        dev = VK_NULL_HANDLE;
    }
    if (instance) { vkDestroyInstance(instance, nullptr); instance = VK_NULL_HANDLE; }
}

void VkCtx::prof_add(const std::string& name, double ms) {
    prof_ms[name] += ms;
    prof_cnt[name] += 1;
}

void VkCtx::dump_profile(FILE* f) const {
    if (prof_ms.empty()) { std::fprintf(f, "PROFILE (no samples)\n"); return; }
    double total = 0.0;
    for (auto& kv : prof_ms) total += kv.second;
    std::vector<std::pair<double, const std::string*>> v;
    for (auto& kv : prof_ms) v.push_back({kv.second, &kv.first});
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first > b.first; });
    std::fprintf(f, "PROFILE total_ms=%.3f (timestamp_period_ns=%.3f)\n", total, timestamp_period_ns);
    if (prof_dropped) std::fprintf(f, "PROFILE dropped_unrecorded_dispatches=%llu\n", (unsigned long long)prof_dropped);
    for (auto& e : v) {
        const std::string& n = *e.second;
        auto it = prof_cnt.find(n);
        uint64_t c = it == prof_cnt.end() ? 0 : it->second;
        std::fprintf(f, "PROFILE  %-18s %10.3f ms  %5.1f%%  n=%llu  avg=%.4f ms\n", n.c_str(), e.first,
                     100.0 * e.first / (total > 0 ? total : 1.0), (unsigned long long)c,
                     c ? e.first / (double)c : 0.0);
    }
    std::fflush(f);
}

static uint32_t pick_memory_type(const VkPhysicalDeviceMemoryProperties& mp, const uint64_t* heap_budget,
                                 const uint64_t* heap_used, uint32_t typeBits, uint64_t bytes,
                                 VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) {
    int best = -1, best_score = -1;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if (!(typeBits & (1u << i))) continue;
        VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
        if ((f & required) != required) continue;
        uint32_t h = mp.memoryTypes[i].heapIndex;
        uint64_t rem = heap_budget[h] > heap_used[h] ? heap_budget[h] - heap_used[h] : 0;
        if (bytes > rem) continue; // budget-aware: skip heaps without room
        int score = 0;
        if ((f & preferred) == preferred) score += 10;
        if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && (preferred & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) score += 5;
        if ((f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) && required & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) score += 2;
        if (score > best_score) { best_score = score; best = (int)i; }
    }
    return best < 0 ? UINT32_MAX : (uint32_t)best;
}

VkBuf VkCtx::create_buffer(uint64_t bytes, bool host_required, bool prefer_cached) {
    if (bytes == 0) bytes = 16;
    VkBuf b;
    b.bytes = bytes;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(dev, &bci, nullptr, &b.buf), "vkCreateBuffer");

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, b.buf, &mr);

    uint32_t mt = UINT32_MAX;
    if (host_required) {
        if ((readback_cached && bytes <= (64ull << 20)) || (logits_cached && prefer_cached)) {
            // Opt-in cached readback path: require HOST_VISIBLE|HOST_COHERENT|
            // HOST_CACHED with no DEVICE_LOCAL bias so the cached heap wins
            // cleanly over the WC DEVICE_LOCAL memtypes (3/4/9). Under
            // IRIS_READBACK_CACHED=1 readback-class buffers (<=64 MiB:
            // logits/argmax/activation staging) get the cached heap while
            // multi-hundred-MiB weight tensors keep legacy device-local
            // placement so they cannot exhaust the cached heap before
            // b_logits/b_argmax are allocated. Under IRIS_LOGITS_CACHED=1 only
            // buffers explicitly flagged prefer_cached (b_logits/b_argmax) take
            // this path; everything else keeps the legacy default below.
            const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                               VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            mt = pick_memory_type(memprops, heap_budget, heap_used_ours, mr.memoryTypeBits, mr.size, want, want);
            if (mt == UINT32_MAX) {
                // Cached heap budget exhausted / unavailable: legacy fallback
                // (HOST_VISIBLE|HOST_COHERENT, preferring device-local WC).
                mt = pick_memory_type(memprops, heap_budget, heap_used_ours, mr.memoryTypeBits, mr.size,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                if (mt == UINT32_MAX) {
                    mt = pick_memory_type(memprops, heap_budget, heap_used_ours, mr.memoryTypeBits, mr.size,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                }
            }
        } else {
            // Legacy default path (byte-for-byte unchanged):
            // Require host visible + coherent; prefer device local while its budget has room.
            mt = pick_memory_type(memprops, heap_budget, heap_used_ours, mr.memoryTypeBits, mr.size,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (mt == UINT32_MAX) {
                mt = pick_memory_type(memprops, heap_budget, heap_used_ours, mr.memoryTypeBits, mr.size,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            }
        }
    } else {
        mt = pick_memory_type(memprops, heap_budget, heap_used_ours, mr.memoryTypeBits, mr.size, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
    try {
        if (mt == UINT32_MAX) throw std::runtime_error("no suitable memory type / heap budget for buffer");
        if (host_required && readback_cached && bytes >= (1ull << 20)) {
            auto it = readback_logged.find(bytes);
            if (it == readback_logged.end() || it->second != mt) {
                VkMemoryPropertyFlags mf = memprops.memoryTypes[mt].propertyFlags;
                std::fprintf(stderr, "  readback: host_required buffer bytes=%llu -> memtype[%u] flags=0x%x heap=%u%s\n",
                             (unsigned long long)bytes, mt, mf, memprops.memoryTypes[mt].heapIndex,
                             (mf & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? " HOST_CACHED" : " (legacy device-local)");
                readback_logged[bytes] = mt;
            }
        }
        if (host_required && logits_cached && prefer_cached) {
            VkMemoryPropertyFlags mf = memprops.memoryTypes[mt].propertyFlags;
            std::fprintf(stderr, "  logits_cached: prefer_cached host_required buffer bytes=%llu -> memtype[%u] flags=0x%x heap=%u%s\n",
                         (unsigned long long)bytes, mt, mf, memprops.memoryTypes[mt].heapIndex,
                         (mf & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? " HOST_CACHED" : " (fallback)");
        }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        vk_check(vkAllocateMemory(dev, &mai, nullptr, &b.mem), "vkAllocateMemory");
        vk_check(vkBindBufferMemory(dev, b.buf, b.mem, 0), "vkBindBufferMemory");
        b.heap = memprops.memoryTypes[mt].heapIndex;
        b.alloc_bytes = mr.size;
        heap_used_ours[b.heap] += mr.size;

        VkMemoryPropertyFlags f = memprops.memoryTypes[mt].propertyFlags;
        b.host_visible = (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
        b.coherent = (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        if (host_required && !b.host_visible) throw std::runtime_error("host-visible buffer allocation failed");
        if (b.host_visible) {
            vk_check(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.mapped), "vkMapMemory");
        }
        return b;
    } catch (...) {
        destroy_buffer(b);
        throw;
    }
}

void VkCtx::destroy_buffer(VkBuf& b) {
    if (b.mapped && b.mem) { vkUnmapMemory(dev, b.mem); b.mapped = nullptr; }
    if (b.buf) { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
    if (b.mem) {
        vkFreeMemory(dev, b.mem, nullptr);
        if (b.heap < VK_MAX_MEMORY_HEAPS && heap_used_ours[b.heap] >= b.alloc_bytes) heap_used_ours[b.heap] -= b.alloc_bytes;
        b.mem = VK_NULL_HANDLE;
    }
    b.heap = UINT32_MAX;
    b.alloc_bytes = 0;
    b.bytes = 0;
}

static void submit_and_wait(VkCtx& ctx, VkCommandBuffer cb) {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    vk_check(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
    vk_check(vkQueueWaitIdle(ctx.queue), "vkQueueWaitIdle");
}

static VkMappedMemoryRange aligned_mapped_range(const VkCtx& ctx, const VkBuf& b,
                                                uint64_t offset, uint64_t nbytes) {
    uint64_t atom = ctx.props.limits.nonCoherentAtomSize;
    if (atom == 0) atom = 1;
    uint64_t start = (offset / atom) * atom;
    uint64_t rem = offset + nbytes - start;
    uint64_t size = ((rem + atom - 1) / atom) * atom;
    if (start + size >= b.alloc_bytes) size = VK_WHOLE_SIZE;
    VkMappedMemoryRange mr{};
    mr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    mr.memory = b.mem;
    mr.offset = start;
    mr.size = size;
    return mr;
}

void VkCtx::upload(VkBuf& b, const void* data, uint64_t nbytes, uint64_t offset) {
    if (offset > b.bytes || nbytes > b.bytes - offset) throw std::runtime_error("upload out of bounds");
    if (nbytes == 0) return;
    if (b.mapped) {
        std::memcpy((char*)b.mapped + offset, data, (size_t)nbytes);
        if (!b.coherent) {
            VkMappedMemoryRange mr = aligned_mapped_range(*this, b, offset, nbytes);
            vk_check(vkFlushMappedMemoryRanges(dev, 1, &mr), "vkFlushMappedMemoryRanges");
        }
        return;
    }
    // staging via host-visible temp buffer (RAII cleanup on exception)
    VkBuf stg = create_buffer(nbytes, true);
    VkCommandBuffer cb = VK_NULL_HANDLE;
    try {
        std::memcpy(stg.mapped, data, (size_t)nbytes);
        if (!stg.coherent) {
            VkMappedMemoryRange mr = aligned_mapped_range(*this, stg, 0, nbytes);
            vk_check(vkFlushMappedMemoryRanges(dev, 1, &mr), "vkFlushMappedMemoryRanges");
        }
        cb = alloc_cmd();
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cb, &bi), "begin");
        VkBufferCopy region{0, offset, nbytes};
        vkCmdCopyBuffer(cb, stg.buf, b.buf, 1, &region);
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        vk_check(vkEndCommandBuffer(cb), "end");
        submit_and_wait(*this, cb);
        vkFreeCommandBuffers(dev, cmdpool, 1, &cb);
        cb = VK_NULL_HANDLE;
        destroy_buffer(stg);
    } catch (...) {
        if (cb && cmdpool) vkFreeCommandBuffers(dev, cmdpool, 1, &cb);
        destroy_buffer(stg);
        throw;
    }
}

void VkCtx::download(VkBuf& b, void* dst, uint64_t nbytes, uint64_t offset) {
    if (offset > b.bytes || nbytes > b.bytes - offset) throw std::runtime_error("download out of bounds");
    if (nbytes == 0) return;
    if (b.mapped) {
        if (!b.coherent) {
            VkMappedMemoryRange mr = aligned_mapped_range(*this, b, offset, nbytes);
            vk_check(vkInvalidateMappedMemoryRanges(dev, 1, &mr), "vkInvalidateMappedMemoryRanges");
        }
        std::memcpy(dst, (char*)b.mapped + offset, (size_t)nbytes);
        return;
    }
    VkBuf stg = create_buffer(nbytes, true);
    VkCommandBuffer cb = VK_NULL_HANDLE;
    try {
        cb = alloc_cmd();
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cb, &bi), "begin");
        VkBufferCopy region{offset, 0, nbytes};
        vkCmdCopyBuffer(cb, b.buf, stg.buf, 1, &region);
        vk_check(vkEndCommandBuffer(cb), "end");
        submit_and_wait(*this, cb);
        vkFreeCommandBuffers(dev, cmdpool, 1, &cb);
        cb = VK_NULL_HANDLE;
        if (!stg.coherent) {
            VkMappedMemoryRange mr = aligned_mapped_range(*this, stg, 0, nbytes);
            vk_check(vkInvalidateMappedMemoryRanges(dev, 1, &mr), "vkInvalidateMappedMemoryRanges");
        }
        std::memcpy(dst, stg.mapped, (size_t)nbytes);
        destroy_buffer(stg);
    } catch (...) {
        if (cb && cmdpool) vkFreeCommandBuffers(dev, cmdpool, 1, &cb);
        destroy_buffer(stg);
        throw;
    }
}

VkCommandBuffer VkCtx::alloc_cmd() {
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = cmdpool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    vk_check(vkAllocateCommandBuffers(dev, &ai, &cb), "alloc cmd");
    return cb;
}

VkDescriptorPool VkCtx::create_desc_pool() {
    VkDescriptorPoolSize sz{};
    sz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sz.descriptorCount = 8192 * 8;
    VkDescriptorPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pci.maxSets = 8192;
    pci.poolSizeCount = 1;
    pci.pPoolSizes = &sz;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    vk_check(vkCreateDescriptorPool(dev, &pci, nullptr, &pool), "vkCreateDescriptorPool");
    return pool;
}

Pipeline VkCtx::create_pipeline(const std::string& spv_path, uint32_t n_bindings,
                             uint32_t req_subgroup, bool full_subgroups) {
    std::ifstream f(spv_path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open shader " + spv_path);
    std::vector<char> code((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (code.size() % 4 != 0 || code.empty()) throw std::runtime_error("bad spirv size " + spv_path);

    Pipeline p;
    p.n_bindings = n_bindings;
    {
        size_t slash = spv_path.find_last_of('/');
        std::string base = slash == std::string::npos ? spv_path : spv_path.substr(slash + 1);
        size_t dot = base.rfind(".spv");
        if (dot != std::string::npos) base = base.substr(0, dot);
        p.name = base;
    }

    if ((req_subgroup > 0 || full_subgroups) && !feat_subgroup_size_control)
        throw std::runtime_error("subgroup size control / full subgroups requested but not enabled on device");
    if (req_subgroup > 0 && (req_subgroup < subgroup_min || req_subgroup > subgroup_max ||
                             (req_subgroup & (req_subgroup - 1u)) != 0u))
        throw std::runtime_error("requested subgroup size must be power of two within device bounds");

    try {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = code.size();
        smci.pCode = reinterpret_cast<const uint32_t*>(code.data());
        vk_check(vkCreateShaderModule(dev, &smci, nullptr, &p.mod), "vkCreateShaderModule");

        std::vector<VkDescriptorSetLayoutBinding> b(n_bindings);
        for (uint32_t i = 0; i < n_bindings; ++i) {
            b[i].binding = i;
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = n_bindings;
        dslci.pBindings = b.data();
        vk_check(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &p.dsl), "vkCreateDescriptorSetLayout");

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = 128;
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &p.dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        vk_check(vkCreatePipelineLayout(dev, &plci, nullptr, &p.layout), "vkCreatePipelineLayout");

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = p.mod;
        cpci.stage.pName = "main";
        if (full_subgroups) cpci.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req{};
        if (req_subgroup > 0) {
            req.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
            req.requiredSubgroupSize = req_subgroup;
            cpci.stage.pNext = &req;
        }
        cpci.layout = p.layout;
        vk_check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe), "vkCreateComputePipelines");
        return p;
    } catch (...) {
        destroy_pipeline(p);
        throw;
    }
}

void VkCtx::destroy_pipeline(Pipeline& p) {
    if (!dev) return;
    if (p.pipe) { vkDestroyPipeline(dev, p.pipe, nullptr); p.pipe = VK_NULL_HANDLE; }
    if (p.layout) { vkDestroyPipelineLayout(dev, p.layout, nullptr); p.layout = VK_NULL_HANDLE; }
    if (p.dsl) { vkDestroyDescriptorSetLayout(dev, p.dsl, nullptr); p.dsl = VK_NULL_HANDLE; }
    if (p.mod) { vkDestroyShaderModule(dev, p.mod, nullptr); p.mod = VK_NULL_HANDLE; }
}

// ---------------- Cmd ----------------

Cmd::Cmd(VkCtx& c) : ctx(c) {
    try {
        begin();
    } catch (...) {
        for (auto p : pools) if (ctx.dev) vkDestroyDescriptorPool(ctx.dev, p, nullptr);
        pools.clear();
        if (cb && ctx.dev && ctx.cmdpool) { vkFreeCommandBuffers(ctx.dev, ctx.cmdpool, 1, &cb); cb = VK_NULL_HANDLE; }
        throw;
    }
}

void Cmd::wait_in_flight(bool allow_throw) {
    if (in_flight_fence == VK_NULL_HANDLE || ctx.dev == VK_NULL_HANDLE) return;
    VkResult r = vkWaitForFences(ctx.dev, 1, &in_flight_fence, VK_TRUE, UINT64_MAX);
    if (r == VK_SUCCESS) in_flight_fence = VK_NULL_HANDLE;
    if (allow_throw) vk_check(r, "vkWaitForFences(in_flight)");
}

Cmd::~Cmd() {
    if (ctx.dev != VK_NULL_HANDLE) {
        wait_in_flight(false);
        for (auto p : pools) vkDestroyDescriptorPool(ctx.dev, p, nullptr);
        if (cb && ctx.cmdpool != VK_NULL_HANDLE) vkFreeCommandBuffers(ctx.dev, ctx.cmdpool, 1, &cb);
    }
}

void Cmd::begin() {
    if (cb != VK_NULL_HANDLE) throw std::runtime_error("Cmd::begin called with live command buffer");
    cb = ctx.alloc_cmd();
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
    if (ctx.profiling && ctx.qpool) vkCmdResetQueryPool(cb, ctx.qpool, 0, ctx.qpool_cap);
    prof_names.clear();
    cur_pool = next_pool();
}

VkDescriptorPool Cmd::next_pool() {
    cur_pool = ctx.create_desc_pool();
    pools.push_back(cur_pool);
    cur_pool_used = 0;
    cur_pool_cap = 8192;
    cur_desc_used = 0;
    cur_desc_cap = 8192 * 8;
    return cur_pool;
}

void Cmd::barrier() {
    if (done) throw std::runtime_error("Cmd::barrier called on ended/submitted Cmd");
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cb,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

void Cmd::dispatch(Pipeline& p, const std::vector<const VkBuf*>& bufs, const void* push, uint32_t push_bytes,
                   uint32_t gx, uint32_t gy, uint32_t gz, bool sync) {
    if (done) throw std::runtime_error("Cmd::dispatch called on ended/submitted Cmd");
    if (bufs.size() != p.n_bindings) throw std::runtime_error("dispatch binding count mismatch");
    if (bufs.size() > 16) throw std::runtime_error("too many bindings");
    if (push && push_bytes && (push_bytes > 128u || (push_bytes % 4u) != 0u))
        throw std::runtime_error("dispatch push_bytes must be <=128 and multiple of 4");
    if (gx == 0 || gy == 0 || gz == 0) throw std::runtime_error("dispatch with zero workgroups");
    if (gx > ctx.props.limits.maxComputeWorkGroupCount[0] ||
        gy > ctx.props.limits.maxComputeWorkGroupCount[1] ||
        gz > ctx.props.limits.maxComputeWorkGroupCount[2]) {
        throw std::runtime_error("dispatch exceeds maxComputeWorkGroupCount");
    }
    for (size_t i = 0; i < bufs.size(); ++i) {
        if (!bufs[i] || bufs[i]->buf == VK_NULL_HANDLE) throw std::runtime_error("null buffer in dispatch");
    }
    if (bufs.size() > cur_desc_cap) throw std::runtime_error("dispatch exceeds descriptor pool capacity");
    if (cur_pool_used >= cur_pool_cap || cur_desc_used + (uint32_t)bufs.size() > cur_desc_cap) next_pool();

    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = cur_pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p.dsl;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkResult ar = vkAllocateDescriptorSets(ctx.dev, &ai, &ds);
    if (ar == VK_ERROR_OUT_OF_POOL_MEMORY) {
        next_pool();
        ai.descriptorPool = cur_pool;
        ar = vkAllocateDescriptorSets(ctx.dev, &ai, &ds);
    }
    vk_check(ar, "vkAllocateDescriptorSets");
    cur_pool_used++;
    cur_desc_used += (uint32_t)bufs.size();

    VkDescriptorBufferInfo dbi[16];
    VkWriteDescriptorSet w[16];
    for (size_t i = 0; i < bufs.size(); ++i) {
        dbi[i].buffer = bufs[i]->buf;
        dbi[i].offset = 0;
        dbi[i].range = VK_WHOLE_SIZE;
        w[i] = {};
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = ds;
        w[i].dstBinding = (uint32_t)i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(ctx.dev, (uint32_t)bufs.size(), w, 0, nullptr);

    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
    if (push && push_bytes) {
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    }
    const bool prof_on = ctx.profiling && ctx.qpool;
    const bool rec = prof_on && prof_names.size() < (size_t)(ctx.qpool_cap / 2 - 1);
    if (prof_on && !rec) ++prof_dropped_local;
    if (rec) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ctx.qpool, (uint32_t)(prof_names.size() * 2));
    vkCmdDispatch(cb, gx, gy, gz);
    if (rec) {
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ctx.qpool, (uint32_t)(prof_names.size() * 2 + 1));
        prof_names.push_back(p.name);
    }
    if (sync) barrier();
}

void Cmd::copy_buf(VkBuf& src, VkBuf& dst, uint64_t src_off, uint64_t dst_off, uint64_t bytes) {
    if (done) throw std::runtime_error("Cmd::copy_buf called on ended/submitted Cmd");
    if (bytes == 0) return;
    if (!src.buf || !dst.buf) throw std::runtime_error("Cmd::copy_buf null buffer");
    if (src_off > src.bytes || bytes > src.bytes - src_off ||
        dst_off > dst.bytes || bytes > dst.bytes - dst_off)
        throw std::runtime_error("Cmd::copy_buf out of bounds");
    VkBufferCopy region{src_off, dst_off, bytes};
    vkCmdCopyBuffer(cb, src.buf, dst.buf, 1, &region);
    barrier();
}

void Cmd::submit_wait() {
    if (done) {
        wait_in_flight(true);
        return;
    }
    vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    vk_check(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
    vk_check(vkQueueWaitIdle(ctx.queue), "vkQueueWaitIdle");
    done = true;
    if (ctx.profiling && ctx.qpool && !prof_names.empty()) {
        uint32_t np = (uint32_t)prof_names.size();
        std::vector<uint64_t> ts((size_t)np * 2);
        VkResult r = vkGetQueryPoolResults(ctx.dev, ctx.qpool, 0, np * 2, ts.size() * sizeof(uint64_t),
                                           ts.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        if (r == VK_SUCCESS) {
            double period = ctx.timestamp_period_ns;
            for (uint32_t i = 0; i < np; ++i) {
                uint64_t a = ts[2 * i], b = ts[2 * i + 1];
                if (b >= a) ctx.prof_add(prof_names[i], (double)(b - a) * period / 1e6);
            }
        } else {
            std::fprintf(stderr, "  profile: vkGetQueryPoolResults failed (%d)\n", (int)r);
        }
        prof_names.clear();
    }
    if (prof_dropped_local) { ctx.prof_dropped += prof_dropped_local; prof_dropped_local = 0; }
}

void Cmd::flush() {
    if (!done) submit_wait();
    else wait_in_flight(true);
    // free old command buffer and pools, start fresh
    if (cb) { vkFreeCommandBuffers(ctx.dev, ctx.cmdpool, 1, &cb); cb = VK_NULL_HANDLE; }
    for (auto p : pools) vkDestroyDescriptorPool(ctx.dev, p, nullptr);
    pools.clear();
    cur_pool = VK_NULL_HANDLE;
    cur_pool_used = 0;
    cur_desc_used = 0;
    done = false;
    begin();
}

void Cmd::submit_fence(VkFence fence) {
    if (done) throw std::runtime_error("Cmd::submit_fence called on already-submitted Cmd");
    vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
    vk_check(vkResetFences(ctx.dev, 1, &fence), "vkResetFences");
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    vk_check(vkQueueSubmit(ctx.queue, 1, &si, fence), "vkQueueSubmit(fence)");
    in_flight_fence = fence;
    done = true;
    // Profiling is disabled whenever this path is used (IRIS_DECODE_RING fail-closed),
    // so no vkGetQueryPoolResults / query-pool reset is performed here.
    if (prof_dropped_local) { ctx.prof_dropped += prof_dropped_local; prof_dropped_local = 0; }
}

void Cmd::reuse_reset() {
    wait_in_flight(true);
    if (cb) { vkFreeCommandBuffers(ctx.dev, ctx.cmdpool, 1, &cb); cb = VK_NULL_HANDLE; }
    for (auto p : pools) vkDestroyDescriptorPool(ctx.dev, p, nullptr);
    pools.clear();
    cur_pool = VK_NULL_HANDLE;
    cur_pool_used = 0;
    cur_pool_cap = 0;
    cur_desc_used = 0;
    cur_desc_cap = 0;
    done = false;
    prof_names.clear();
    begin();
}

} // namespace iris
