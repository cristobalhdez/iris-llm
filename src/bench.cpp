#include "vk.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

using namespace iris;

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

int main() {
    try {
    VkCtx ctx;
    ctx.init(true);
    std::printf("BENCH device=\"%s\" feat_int_dot=%d feat_coopmat=%d subgroup=%u-%u subctl=%d ts_period_ns=%.3f\n",
                ctx.props.deviceName, (int)ctx.feat_int_dot, (int)ctx.feat_coopmat, ctx.subgroup_min, ctx.subgroup_max, (int)ctx.feat_subgroup_size_control, ctx.timestamp_period_ns);

    // Cooperative matrix property enumeration probe (Batch 0).
    {
        auto fn = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            vkGetInstanceProcAddr(ctx.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        if (!fn) {
            std::printf("COOPMAT props: entrypoint unavailable\n");
        } else {
            uint32_t n = 0;
            VkResult r = fn(ctx.phys, &n, nullptr);
            std::printf("COOPMAT props: count=%u result=%d\n", n, (int)r);
            if (r == VK_SUCCESS && n > 0) {
                std::vector<VkCooperativeMatrixPropertiesKHR> ps(n);
                for (auto& x : ps) {
                    x = VkCooperativeMatrixPropertiesKHR{};
                    x.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                }
                r = fn(ctx.phys, &n, ps.data());
                if (r == VK_SUCCESS && n <= ps.size()) {
                    for (uint32_t i = 0; i < n; ++i) {
                        std::printf("COOPMAT  M=%u N=%u K=%u A=%d B=%d C=%d R=%d sat=%d scope=%d\n",
                                    ps[i].MSize, ps[i].NSize, ps[i].KSize, (int)ps[i].AType, (int)ps[i].BType,
                                    (int)ps[i].CType, (int)ps[i].ResultType, (int)ps[i].saturatingAccumulation, (int)ps[i].scope);
                    }
                } else {
                    std::printf("COOPMAT props: second query failed result=%d count=%u cap=%zu\n",
                                (int)r, n, ps.size());
                }
            }
        }
    }

    struct IdleGuard {
        VkCtx& ctx;
        ~IdleGuard() { if (ctx.dev != VK_NULL_HANDLE) vkDeviceWaitIdle(ctx.dev); }
    };
    struct PipeGuard {
        VkCtx& ctx;
        Pipeline p{};
        PipeGuard(VkCtx& c, Pipeline pp) : ctx(c), p(pp) {}
        PipeGuard(const PipeGuard&) = delete;
        PipeGuard& operator=(const PipeGuard&) = delete;
        ~PipeGuard() { if (p.pipe != VK_NULL_HANDLE) ctx.destroy_pipeline(p); }
    };
    struct BufGuard {
        VkCtx& ctx;
        VkBuf b{};
        BufGuard(VkCtx& c, VkBuf bb) : ctx(c), b(bb) {}
        BufGuard(const BufGuard&) = delete;
        BufGuard& operator=(const BufGuard&) = delete;
        ~BufGuard() { if (b.buf != VK_NULL_HANDLE) ctx.destroy_buffer(b); }
    };

    std::string sdir = std::string(IRIS_SHADER_DIR);
    {
    PipeGuard pg_bw{ctx, ctx.create_pipeline(sdir + "/bench_bw.spv", 2)};
    PipeGuard pg_dot{ctx, ctx.create_pipeline(sdir + "/bench_dot4.spv", 1)};
    PipeGuard pg_fma{ctx, ctx.create_pipeline(sdir + "/bench_fma.spv", 1)};
    IdleGuard idle_guard{ctx};
    Pipeline& p_bw = pg_bw.p;
    Pipeline& p_dot = pg_dot.p;
    Pipeline& p_fma = pg_fma.p;

    auto median_of = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    // ---- DRAM read bandwidth ----
    {
        const uint64_t bytes = 1024ull << 20;
        BufGuard g_in{ctx, ctx.create_buffer(bytes, false)};
        BufGuard g_out{ctx, ctx.create_buffer(8ull << 20, false)};
        VkBuf& in = g_in.b;
        VkBuf& out = g_out.b;
        struct PCbw { uint32_t n4; uint32_t iters; };
        PCbw pc{(uint32_t)(bytes / 16), 1u};
        const uint32_t grid = 2048; // 2048*256 = 524288 threads
        auto run = [&]() {
            Cmd c(ctx);
            c.dispatch(p_bw, {&in, &out}, &pc, sizeof(pc), grid, 1, 1);
            c.submit_wait();
        };
        run();
        std::vector<double> gbs;
        for (int r = 0; r < 5; ++r) {
            double t0 = now_ms();
            run();
            double t1 = now_ms();
            double ms = t1 - t0;
            double v = (double)bytes / (ms / 1000.0) / 1e9;
            gbs.push_back(v);
            std::printf("BW   run %d: %.3f ms  %.2f GB/s\n", r, ms, v);
        }
        std::printf("BW   median %.2f GB/s (1 GiB read, grid=%u)\n", median_of(gbs), grid);
    }

    // ---- int8 dot4 compute peak ----
    {
        const uint32_t grid = 4096; // 1,048,576 threads
        const uint32_t threads = grid * 256u;
        const uint32_t iters = 2048u;
        BufGuard g_out{ctx, ctx.create_buffer((uint64_t)threads * 4, false)};
        VkBuf& out = g_out.b;
        struct PCd { uint32_t iters; };
        PCd pc{iters};
        auto run = [&]() {
            Cmd c(ctx);
            c.dispatch(p_dot, {&out}, &pc, sizeof(pc), grid, 1, 1);
            c.submit_wait();
        };
        run();
        std::vector<double> gm;
        for (int r = 0; r < 5; ++r) {
            double t0 = now_ms();
            run();
            double t1 = now_ms();
            double ms = t1 - t0;
            double macs = (double)threads * iters * 8.0 * 4.0;
            double v = macs / (ms / 1000.0) / 1e9;
            gm.push_back(v);
            std::printf("DOT4 run %d: %.3f ms  %.2f GMAC/s\n", r, ms, v);
        }
        std::printf("DOT4 median %.2f GMAC/s (threads=%u iters=%u 8 dot4/iter)\n", median_of(gm), threads, iters);
    }

    // ---- fp32 FMA compute peak ----
    {
        const uint32_t grid = 4096;
        const uint32_t threads = grid * 256u;
        const uint32_t iters = 2048u;
        BufGuard g_out{ctx, ctx.create_buffer((uint64_t)threads * 4, false)};
        VkBuf& out = g_out.b;
        struct PCf { uint32_t iters; };
        PCf pc{iters};
        auto run = [&]() {
            Cmd c(ctx);
            c.dispatch(p_fma, {&out}, &pc, sizeof(pc), grid, 1, 1);
            c.submit_wait();
        };
        run();
        std::vector<double> gf;
        for (int r = 0; r < 5; ++r) {
            double t0 = now_ms();
            run();
            double t1 = now_ms();
            double ms = t1 - t0;
            double flops = (double)threads * iters * 8.0 * 2.0;
            double v = flops / (ms / 1000.0) / 1e12;
            gf.push_back(v);
            std::printf("FMA  run %d: %.3f ms  %.3f TFLOP/s\n", r, ms, v);
        }
        std::printf("FMA  median %.3f TFLOP/s (threads=%u iters=%u 8 fma/iter)\n", median_of(gf), threads, iters);
    }

    // ---- cooperative-matrix int8 (16x16x16) compute peak ----
    if (ctx.feat_coopmat) {
        Pipeline p_coop{};
        VkBuf out{};
        try {
            p_coop = ctx.create_pipeline(sdir + "/bench_coop8.spv", 1);
            const uint32_t grid = 1024;   // 1024 subgroups of 64 threads
            const uint32_t iters = 4096u;
            out = ctx.create_buffer((uint64_t)grid * 2 * 4, false);
            struct PCc { uint32_t iters; };
            PCc pc{iters};
            auto run = [&]() {
                Cmd c(ctx);
                c.dispatch(p_coop, {&out}, &pc, sizeof(pc), grid, 1, 1);
                c.submit_wait();
            };
            run();
            std::vector<double> gm;
            for (int r = 0; r < 5; ++r) {
                double t0 = now_ms();
                run();
                double t1 = now_ms();
                double ms = t1 - t0;
                double macs = (double)grid * iters * 8.0 * 4096.0;
                double v = macs / (ms / 1000.0) / 1e9;
                gm.push_back(v);
                std::printf("COOP8 run %d: %.3f ms  %.2f GMAC/s\n", r, ms, v);
            }
            std::printf("COOP8 median %.2f GMAC/s (grid=%u subgroups iters=%u 8 muladd/iter)\n", median_of(gm), grid, iters);
        } catch (const std::exception& e) {
            std::printf("COOP8 failed: %s\n", e.what());
        }
        if (out.buf != VK_NULL_HANDLE) ctx.destroy_buffer(out);
        if (p_coop.pipe != VK_NULL_HANDLE) ctx.destroy_pipeline(p_coop);
    } else {
        std::printf("COOP8 skipped: cooperative matrix not enabled\n");
    }

    // ---- cooperative-matrix int8 wave32 (required subgroup size 32, full subgroups) ----
    if (ctx.feat_coopmat && ctx.feat_subgroup_size_control) {
        Pipeline p32{};
        VkBuf out{};
        try {
            p32 = ctx.create_pipeline(sdir + "/bench_coop8_32.spv", 1, 32, true);
            const uint32_t grid = 2048;  // 2048 WGs of 32 threads = 2048 subgroups
            const uint32_t iters = 4096u;
            out = ctx.create_buffer((uint64_t)grid * 2 * 4, false);
            struct PCc { uint32_t iters; };
            PCc pc{iters};
            auto run = [&]() {
                Cmd c(ctx);
                c.dispatch(p32, {&out}, &pc, sizeof(pc), grid, 1, 1);
                c.submit_wait();
            };
            run();
            std::vector<double> gm;
            for (int r = 0; r < 5; ++r) {
                double t0 = now_ms(); run(); double t1 = now_ms();
                double ms = t1 - t0;
                double macs = (double)grid * iters * 8.0 * 4096.0;
                double v = macs / (ms / 1000.0) / 1e9;
                gm.push_back(v);
                std::printf("COOP8_32 run %d: %.3f ms  %.2f GMAC/s\n", r, ms, v);
            }
            std::printf("COOP8_32 median %.2f GMAC/s (subgroup=32 required, grid=%u iters=%u 8 muladd/iter)\n", median_of(gm), grid, iters);
        } catch (const std::exception& e) {
            std::printf("COOP8_32 failed: %s\n", e.what());
        }
        if (out.buf != VK_NULL_HANDLE) ctx.destroy_buffer(out);
        if (p32.pipe != VK_NULL_HANDLE) ctx.destroy_pipeline(p32);
    }
    } // idle_guard waits for device idle before pg_fma/pg_dot/pg_bw destroy
    ctx.shutdown();
    return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
