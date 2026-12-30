#pragma once
#include <vulkan/vulkan.h>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>

namespace iris {

inline void vk_check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "Vulkan error %d at %s", (int)r, what);
        throw std::runtime_error(msg);
    }
}

struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint64_t bytes = 0;
    uint64_t alloc_bytes = 0;
    void* mapped = nullptr;
    bool host_visible = false;
    bool coherent = false;
    uint32_t heap = UINT32_MAX;
    uint32_t ir_dtype = 0;      // iris::DType for weight buffers (F32=0, Q8_0=1, Q4_AFFINE_G128=2)
    uint64_t q4_nib_off = 0;    // Q4 split-plane byte offsets/layout metadata
    uint64_t q4_meta_off = 0;
    uint64_t q4_meta_stride = 0;
    bool q4_tiled = false;
    uint32_t q4_tile_rows = 0;
    VkBuf* out8 = nullptr;
    VkBuf* outidx = nullptr;
    uint32_t outK = 0;
    uint32_t outKpad = 0;
};

struct Pipeline {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkShaderModule mod = VK_NULL_HANDLE;
    uint32_t n_bindings = 0;
    std::string name;
};

class VkCtx {
public:
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool cmdpool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memprops{};
    VkPhysicalDeviceProperties props{};
    uint64_t heap_budget[VK_MAX_MEMORY_HEAPS]{};
    uint64_t heap_used_ours[VK_MAX_MEMORY_HEAPS]{};

    bool feat_int_dot = false;
    bool feat_coopmat = false;
    bool feat_subgroup_size_control = false;
    uint32_t subgroup_min = 0;
    uint32_t subgroup_max = 0;
    bool profiling = false;
    bool readback_cached = false;   // opt-in IRIS_READBACK_CACHED=1: prefer HOST_CACHED for host_required buffers
    bool logits_cached = false;     // opt-in IRIS_LOGITS_CACHED=1: prefer HOST_CACHED ONLY for buffers flagged prefer_cached
    std::map<uint64_t, uint32_t> readback_logged; // unique (bytes -> memtype) already logged under readback_cached
    VkQueryPool qpool = VK_NULL_HANDLE;
    uint32_t qpool_cap = 0;
    double timestamp_period_ns = 0.0;
    std::map<std::string, double> prof_ms;
    std::map<std::string, uint64_t> prof_cnt;
    uint64_t prof_dropped = 0;

    ~VkCtx();
    void init(bool verbose = true);
    void shutdown();
    void prof_add(const std::string& name, double ms);
    void dump_profile(FILE* f = stderr) const;

    // Create a buffer. host_required: accessible from CPU (mapped). prefer device-local memory.
    // prefer_cached: only honored under IRIS_LOGITS_CACHED=1 (b_logits/b_argmax readback buffers).
    VkBuf create_buffer(uint64_t bytes, bool host_required, bool prefer_cached = false);
    void destroy_buffer(VkBuf& b);
    void upload(VkBuf& b, const void* data, uint64_t nbytes, uint64_t offset = 0);
    void download(VkBuf& b, void* dst, uint64_t nbytes, uint64_t offset = 0);

    Pipeline create_pipeline(const std::string& spv_path, uint32_t n_bindings,
                             uint32_t req_subgroup = 0, bool full_subgroups = false);
    void destroy_pipeline(Pipeline& p);

    // one-shot command helpers used by Cmd
    VkDescriptorPool create_desc_pool();
    VkCommandBuffer alloc_cmd();
};

class Cmd {
public:
    VkCtx& ctx;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> pools;
    VkDescriptorPool cur_pool = VK_NULL_HANDLE;
    uint32_t cur_pool_used = 0;
    uint32_t cur_pool_cap = 0;
    uint32_t cur_desc_used = 0;
    uint32_t cur_desc_cap = 0;
    VkFence in_flight_fence = VK_NULL_HANDLE;
    bool done = false;

    explicit Cmd(VkCtx& c);
    ~Cmd();

    void begin();
    void dispatch(Pipeline& p, const std::vector<const VkBuf*>& bufs, const void* push, uint32_t push_bytes,
                  uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, bool sync = true);
    void copy_buf(VkBuf& src, VkBuf& dst, uint64_t src_off, uint64_t dst_off, uint64_t bytes);
    void barrier();
    void submit_wait();
    // Submit+wait current command buffer, then start a fresh one (keeps Cmd usable).
    void flush();
    // Opt-in IRIS_DECODE_RING=1: end the current command buffer, reset `fence` and
    // vkQueueSubmit it signalling `fence` WITHOUT waiting. The caller must wait on the
    // fence (vkWaitForFences) before touching the command buffer or its descriptor
    // pools again. Profiling query-pool readback is not performed here (the decode ring
    // fails closed when ctx.profiling is active, so the shared query pool is untouched).
    void submit_fence(VkFence fence);
    // Frees the current command buffer and descriptor pools and begins a fresh command
    // buffer (keeps Cmd usable). The caller MUST have waited on the submitting fence /
    // queue idle first: the GPU must no longer be using the old cb or its pools.
    void reuse_reset();
    void wait_in_flight(bool allow_throw = true);
private:
    std::vector<std::string> prof_names;
    uint64_t prof_dropped_local = 0;
private:
    VkDescriptorPool next_pool();
};

} // namespace iris
