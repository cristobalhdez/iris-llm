// Standalone CPU unit test for src/dflash_adaptive.hpp (IRIS_DFLASH_ADAPTIVE_NMAX=1).
// No Vulkan/GPU dependency; compiles and runs anywhere:
//   g++ -O2 -std=c++20 -Isrc scripts/test_dflash_adaptive.cpp -o /tmp/t_dflash_adaptive && /tmp/t_dflash_adaptive
// Covers: env-threshold parsing/validation, confidence gate (sampled q_max and
// greedy margin), m==0 bailout, cap/ceiling clamping, EMA cap dynamics and
// collapse->recovery / probe behavior (no permanent lock-in at nmax_ema=2).

#include "dflash_adaptive.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

using namespace iris_dflash_adaptive;

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            ++g_pass;                                                          \
        } else {                                                               \
            ++g_fail;                                                          \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);          \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
        }                                                                      \
    } while (0)

static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

static void test_parse() {
    ConfThresholds def{};
    CHECK(near(def.theta_step, 0.20, 1e-6), "default step %g", (double)def.theta_step);
    CHECK(near(def.theta_chain, 0.08, 1e-6), "default chain %g", (double)def.theta_chain);
    CHECK(near(def.theta_bail, 0.12, 1e-6), "default bail %g", (double)def.theta_bail);

    ConfThresholds t{};
    CHECK(parse_conf_thresholds("0.3,0.1,0.25", t), "valid triple rejected");
    CHECK(near(t.theta_step, 0.3, 1e-6) && near(t.theta_chain, 0.1, 1e-6) && near(t.theta_bail, 0.25, 1e-6),
          "parsed values wrong %g %g %g", (double)t.theta_step, (double)t.theta_chain, (double)t.theta_bail);

    CHECK(parse_conf_thresholds(" 0.5 , 0.25 , 1.0 ", t), "space-padded / upper-bound 1.0 rejected");
    CHECK(near(t.theta_step, 0.5, 1e-6) && near(t.theta_chain, 0.25, 1e-6) && near(t.theta_bail, 1.0, 1e-6),
          "space-padded values wrong");
    // 1e-3 is fine; upper bound inclusive.
    CHECK(parse_conf_thresholds("0.001,0.001,0.001", t), "small valid values rejected");

    // Empty -> defaults, true.
    t.theta_step = 42.0f;
    CHECK(parse_conf_thresholds("", t), "empty string should be accepted as defaults");
    CHECK(near(t.theta_step, 0.20, 1e-6), "empty string did not reset defaults");

    struct Bad { const char* s; } bad[] = {
        {"0.2,0.08"},            // too few
        {"0.2,0.08,0.12,0.5"},   // too many
        {"0.2,0.08,abc"},        // garbage field
        {"0,0.08,0.12"},         // zero (must be in (0,1])
        {"-0.2,0.08,0.12"},      // negative
        {"1.01,0.08,0.12"},      // > 1
        {"0.2,0,0.12"},          // zero chain
        {"0.2,0.08,2"},          // > 1 bail
        {"nan,0.08,0.12"},       // non-finite
        {"inf,0.08,0.12"},       // non-finite
        {"0.2,0.08,0.12x"},      // trailing junk
        {"0.2 0.08 0.12"},       // wrong separator
        {"0.2,,0.12"},           // empty field
        {"  ",                   // whitespace only
         },
    };
    for (const auto& b : bad) {
        ConfThresholds bt{};
        bt.theta_step = -1.0f;
        const bool ok = parse_conf_thresholds(b.s, bt);
        CHECK(!ok, "garbage '%s' accepted", b.s);
        if (!ok) CHECK(near(bt.theta_step, 0.20, 1e-6) && near(bt.theta_chain, 0.08, 1e-6) &&
                           near(bt.theta_bail, 0.12, 1e-6),
                       "garbage '%s' did not reset to defaults", b.s);
    }
    CHECK(parse_conf_thresholds(nullptr, t), "null raw should be accepted as defaults");
}

static void test_gate_sampled() {
    const ConfThresholds th{};
    bool bail = false;

    // High confidence: all 7 kept, chain 0.9^7 = 0.478 >= 0.08.
    const float hi[7] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
    CHECK(gate_draft_length(hi, 7, th, &bail) == 7 && !bail, "high-conf gate");

    // Pure determinism: repeated call identical.
    bool bail2 = false;
    CHECK(gate_draft_length(hi, 7, th, &bail2) == 7 && bail2 == bail, "gate not deterministic");

    // qmax0 < theta_bail (0.12) -> immediate m=0 bail even with later high rows.
    const float verylow[4] = {0.10f, 0.99f, 0.99f, 0.99f};
    CHECK(gate_draft_length(verylow, 4, th, &bail) == 0 && bail, "theta_bail bailout");

    // qmax0 in [theta_bail, theta_step) -> m=0 via step gate, not bail.
    const float midlow[4] = {0.15f, 0.99f, 0.99f, 0.99f};
    CHECK(gate_draft_length(midlow, 4, th, &bail) == 0 && !bail, "theta_step r=0 stop");

    // First step miss stops and ignores later high rows (strict prefix).
    const float step_miss[5] = {0.5f, 0.5f, 0.19f, 1.0f, 1.0f};
    CHECK(gate_draft_length(step_miss, 5, th, &bail) == 2 && !bail, "step miss prefix");

    // Chain threshold: 0.5^3 = 0.125; 0.125*0.7 = 0.0875 >= 0.08 keep 4;
    // 0.125*0.6 = 0.075 < 0.08 stop at 3.
    const float chain_ok[5] = {0.5f, 0.5f, 0.5f, 0.7f, 0.7f};
    CHECK(gate_draft_length(chain_ok, 5, th, &bail) == 4 && !bail,
          "chain gate above threshold -> %d", gate_draft_length(chain_ok, 5, th, &bail));
    const float chain_stop[5] = {0.5f, 0.5f, 0.5f, 0.6f, 0.9f};
    CHECK(gate_draft_length(chain_stop, 5, th, &bail) == 3 && !bail,
          "chain gate below threshold -> %d", gate_draft_length(chain_stop, 5, th, &bail));

    // n == 0 / null -> 0, no bail.
    CHECK(gate_draft_length(hi, 0, th, &bail) == 0 && !bail, "n=0");
    CHECK(gate_draft_length(nullptr, 7, th, &bail) == 0 && !bail, "null qmax");

    // NaN / negative -> fail-closed (conf 0 -> bail at r=0).
    const float nan0[3] = {std::nanf(""), 0.9f, 0.9f};
    CHECK(gate_draft_length(nan0, 3, th, &bail) == 0 && bail, "NaN fail-closed");
    const float neg0[3] = {-0.5f, 0.9f, 0.9f};
    CHECK(gate_draft_length(neg0, 3, th, &bail) == 0 && bail, "negative fail-closed");
    const float clamp1[3] = {1.5f, 1.5f, 1.5f};
    CHECK(gate_draft_length(clamp1, 3, th, &bail) == 3 && !bail, ">1 clamped");

    // Custom thresholds respected.
    ConfThresholds strict{};
    strict.theta_step = 0.8f;
    strict.theta_chain = 0.5f;
    strict.theta_bail = 0.5f;
    const float q_mid[4] = {0.9f, 0.7f, 0.9f, 0.9f};
    // r0: q=0.9>=0.8, chain=0.9>=0.5 keep1; r1: q=0.7<0.8 stop -> m=1.
    CHECK(gate_draft_length(q_mid, 4, strict, &bail) == 1 && !bail, "custom strict thresholds");
    const float q_bail[4] = {0.4f, 0.9f, 0.9f, 0.9f};
    CHECK(gate_draft_length(q_bail, 4, strict, &bail) == 0 && bail, "custom theta_bail");
}

static void test_margin_conf() {
    const ConfThresholds th{};
    bool bail = false;

    CHECK(margin_to_conf(0.0f) == 0.0f, "margin 0");
    CHECK(margin_to_conf(-1.0f) == 0.0f, "negative margin");
    CHECK(margin_to_conf(std::nanf("")) == 0.0f, "NaN margin");
    CHECK(margin_to_conf(1e9f) == 1.0f, "huge margin saturates");
    CHECK(near(margin_to_conf(0.127833f), 0.12, 1e-3), "margin->conf scale: %g", (double)margin_to_conf(0.127833f));
    // Monotone increasing.
    float prev = -1.0f;
    for (float m = 0.0f; m <= 8.0f; m += 0.25f) {
        const float c = margin_to_conf(m);
        CHECK(c >= prev && c >= 0.0f && c <= 1.0f, "margin_to_conf monotone/bounded at %g", m);
        prev = c;
    }

    // Greedy margin gate (same thresholds, confidence from margin):
    // margin 5 -> conf 0.993 -> chain 0.993^7 = 0.953 >= 0.08 -> 7 kept.
    float gm[7];
    for (int i = 0; i < 7; ++i) gm[i] = margin_to_conf(5.0f);
    CHECK(gate_draft_length(gm, 7, th, &bail) == 7 && !bail, "greedy high margin");
    // margin 0.5 -> conf 0.393: 0.393^1=.393>=.08, ^2=.155>=.08, ^3=.0608<.08 -> m=2.
    float g05[7];
    for (int i = 0; i < 7; ++i) g05[i] = margin_to_conf(0.5f);
    CHECK(gate_draft_length(g05, 7, th, &bail) == 2 && !bail,
          "greedy margin 0.5 -> m=%d", gate_draft_length(g05, 7, th, &bail));
    // margin 0 (exact tie) -> conf 0 -> bail m=0.
    float g0[7];
    for (int i = 0; i < 7; ++i) g0[i] = margin_to_conf(0.0f);
    CHECK(gate_draft_length(g0, 7, th, &bail) == 0 && bail, "greedy tie bail");
    // margin 0.1 -> conf 0.0952 < theta_bail 0.12 -> bail m=0.
    float g01[7];
    for (int i = 0; i < 7; ++i) g01[i] = margin_to_conf(0.1f);
    CHECK(gate_draft_length(g01, 7, th, &bail) == 0 && bail, "greedy ultra-low margin bail");
}

static void test_ema() {
    // Structural invariants: promotion thresholds strictly below the max
    // accepted count achievable at the lower cap (guarantees recovery), and
    // kPromote7 > 2.0 so cap 2 promotes cleanly 2 -> 4 -> 7.
    CHECK(NmaxEma::kInitialCap == 4, "kInitialCap must match baseline nmax=4");
    CHECK(NmaxEma::kPromote4 < 2.0 && NmaxEma::kPromote4 > 1.0, "kPromote4 in (1.0, 2.0)");
    CHECK(NmaxEma::kPromote7 > 2.0 && NmaxEma::kPromote7 < 4.0, "kPromote7 in (2.0, 4.0)");
    CHECK(near(NmaxEma::kAlpha, 1.0 / 8.0, 1e-12), "alpha == 1/8");
    CHECK(NmaxEma::kWindow == 8, "window == 8");

    // 1) Fresh state: cap starts at kInitialCap=4 (no cold-start penalty vs
    //    baseline nmax=4); deterministic full acceptance promotes 4 -> 7 on
    //    cycle 1, and a zero-acceptance cycle 0 drops immediately to cap 2.
    {
        NmaxEma e;
        CHECK(e.ema() == 0.0, "fresh ema 0");
        CHECK(e.cap_for_cycle(7) == 4, "initial cap 4");
        int cap = e.cap_for_cycle(7);
        int cycles_to_7 = -1;
        for (int c = 1; c <= 20; ++c) {
            const int used = cap;
            CHECK(used == 2 || used == 4 || used == 7, "cap must be in {2,4,7}: %d", used);
            e.note_cycle(used, used);  // full acceptance at the chosen cap
            cap = e.cap_for_cycle(7);
            if (cycles_to_7 < 0 && cap == 7) cycles_to_7 = c;
        }
        CHECK(cycles_to_7 == 1, "promotion 4 -> 7 on full acceptance took %d cycles", cycles_to_7);
        CHECK(cap == 7, "final cap should be 7, got %d", cap);

        NmaxEma e_bail;
        CHECK(e_bail.cap_for_cycle(7) == 4, "initial cap 4");
        e_bail.note_cycle(4, 0);
        CHECK(e_bail.cap_for_cycle(7) == 2, "zero acceptance on cycle 0 must drop to cap 2");
    }

    // 2) Bias correction: a single accepted=2 sample reads ema == 2.0 (not 0.25)
    //    and lands in cap 4 (since 1.10 <= 2.0 < 2.05).
    {
        NmaxEma e;
        e.note_cycle(2, 2);
        CHECK(near(e.ema(), 2.0, 1e-9), "bias-corrected ema after one sample = %g", e.ema());
        CHECK(e.ema_cap() == 4, "ema_cap after one accepted=2 should be 4");
    }

    // 2b) Realistic sampled-code acceptance (~75% per token -> mean ~2.1 accepted at cap 4,
    //     e.g. alternating 2 and 3 accepted drafts) must promote to cap 7 instead of
    //     deadlocking at cap 4 (which happened under the old kPromote7 = 3.00).
    {
        NmaxEma e;
        int promoted7 = -1;
        for (int c = 1; c <= 16; ++c) {
            const int used = e.cap_for_cycle(7);
            const int acc = (c % 2 == 0) ? 3 : 2;  // mean 2.5 accepted at cap 4
            e.note_cycle(used, acc);
            if (e.cap_for_cycle(7) == 7) { promoted7 = c; break; }
        }
        CHECK(promoted7 > 0 && promoted7 <= 4, "75%%-acceptance code must unlock cap 7 quickly, got %d", promoted7);
    }

    // 3) Collapse then deterministic return: 64 zero-acceptance cycles drop
    //    after cycle 0 to cap 2 (with periodic cap-4 probes), then full
    //    acceptance recovers 2 -> 4 -> 7 without lock-in.
    {
        NmaxEma e;
        int floor_cycles = 0, probe_cycles = 0;
        for (int c = 0; c < 64; ++c) {
            const int used = e.cap_for_cycle(7);
            if (c == 0) {
                CHECK(used == 4 && !e.probe_this_cycle(), "cycle 0 cold-start cap 4");
            } else if (e.probe_this_cycle()) {
                ++probe_cycles;
                CHECK(used == 4, "probe cap 4, got %d", used);
            } else {
                CHECK(used == 2, "collapsed non-probe cap should be 2, got %d", used);
                ++floor_cycles;
            }
            e.note_cycle(used, 0);  // bail / complete rejection
        }
        CHECK(e.ema() < 1e-3, "collapsed ema should be ~0, got %g", e.ema());
        CHECK(e.ema_cap() == 2, "collapsed ema_cap must be 2");
        CHECK(e.probes_scheduled() >= 3, "expected periodic probes during collapse, got %d", e.probes_scheduled());
        CHECK(probe_cycles >= 3, "expected probe cycles, got %d", probe_cycles);
        CHECK(floor_cycles == 63 - probe_cycles, "floor cycle accounting");

        int recovered4 = -1, recovered7 = -1;
        for (int c = 1; c <= 40; ++c) {
            const int used = e.cap_for_cycle(7);
            e.note_cycle(used, used);  // deterministic span: full acceptance
            if (recovered4 < 0 && used >= 4) recovered4 = c;
            if (recovered7 < 0 && used >= 7) recovered7 = c;
            if (recovered7 > 0 && c >= recovered7 + 2) break;
        }
        CHECK(recovered4 > 0 && recovered4 <= 12, "post-collapse recovery to 4 took %d cycles", recovered4);
        CHECK(recovered7 > 0 && recovered7 <= 24, "post-collapse recovery to 7 took %d cycles", recovered7);
        CHECK(e.cap_for_cycle(7) == 7, "post-recovery cap must stay 7, got %d", e.cap_for_cycle(7));
    }

    // 4) Probe from cap 2 -> 4: sustained accepted=1 keeps ema at ~1.0 < kPromote4
    //    (base cap 2 after cycle 0), yet a one-shot probe at cap 4 fires after
    //    kProbeAfterStuck floor-2 cycles.
    {
        NmaxEma e;
        int first_probe = -1;
        for (int c = 1; c <= 45; ++c) {
            const int used = e.cap_for_cycle(7);
            if (c == 1) {
                CHECK(used == 4 && !e.probe_this_cycle(), "cycle 1 cold-start cap 4");
            } else if (e.probe_this_cycle()) {
                CHECK(used == 4, "probe must use cap 4, got %d", used);
                if (first_probe < 0) first_probe = c;
            } else {
                CHECK(used == 2, "non-probe cap should be 2, got %d", used);
            }
            // accepted=1 regardless of cap (target rejects above 1)
            e.note_cycle(used, 1);
            CHECK(e.ema_cap() <= 2, "accepted=1 EMA must never promote by itself (%g)", e.ema());
        }
        CHECK(first_probe == NmaxEma::kProbeAfterStuck + 2,
              "first probe expected at cycle %d, got %d", NmaxEma::kProbeAfterStuck + 2, first_probe);
        CHECK(e.probes_scheduled() >= 2, "expected repeated probes, got %d", e.probes_scheduled());
    }

    // 4b) Probe from cap 4 -> 7: sustained accepted=2 keeps ema at 2.0 in [kPromote4, kPromote7),
    //     scheduling a periodic 1-cycle cap-7 probe under ceiling >= 7 (and holding it if ceiling <= 4).
    {
        NmaxEma e;
        int probe7_seen = 0;
        for (int c = 1; c <= 24; ++c) {
            const int used = e.cap_for_cycle(7);
            if (e.probe_this_cycle()) {
                CHECK(used == 7, "cap-4 probe must test cap 7, got %d", used);
                ++probe7_seen;
            } else {
                CHECK(used == 4, "non-probe cap at accepted=2 should be 4, got %d", used);
            }
            e.note_cycle(used, 2);
        }
        CHECK(probe7_seen >= 2, "expected periodic cap-7 probes from cap 4, got %d", probe7_seen);
    }

    // 5) A pending probe must not be consumed when the ceiling forbids it.
    {
        NmaxEma e;
        e.note_cycle(4, 0);  // drop out of initial cap 4 into floor cap 2
        for (int c = 0; c < NmaxEma::kProbeAfterStuck; ++c) {
            const int used = e.cap_for_cycle(7);
            e.note_cycle(used, 0);
        }
        const int used_low = e.cap_for_cycle(2);
        CHECK(used_low == 2 && !e.probe_this_cycle(), "probe must not fire under ceiling 2");
        const int used_hi = e.cap_for_cycle(7);
        CHECK(used_hi == 4 && e.probe_this_cycle(), "probe must still fire once ceiling allows 4");
    }

    // 6) Ceiling clamp on every cycle: cap never exceeds ceiling.
    {
        NmaxEma e;
        for (int c = 0; c < 20; ++c) {
            const int used = e.cap_for_cycle(7);
            e.note_cycle(used, used);
        }
        CHECK(e.cap_for_cycle(7) == 7, "cap 7 at ceiling 7");
        CHECK(e.cap_for_cycle(5) == 5, "ceiling 5 clamps to 5");
        CHECK(e.cap_for_cycle(4) == 4, "ceiling 4 clamps to 4");
        CHECK(e.cap_for_cycle(3) == 3, "ceiling 3 clamps to 3");
        CHECK(e.cap_for_cycle(0) == 0, "ceiling 0 clamps to 0");
    }

    // 7) Serve-style cap/room clamp arithmetic: effective nmax = min(cap, room)
    //    never exceeds MAX_SEQ - cur_pos - 1 and T_verify = m + 1 >= 1.
    {
        const int block_cap = 7;
        NmaxEma e;
        for (int room = 0; room <= 9; ++room) {
            const int cap = e.cap_for_cycle(block_cap);
            const int nmax_use = std::min(cap, room > 0 ? room : 0);
            CHECK(nmax_use >= 0 && nmax_use <= std::min(block_cap, room), "room clamp room=%d", room);
            const int m = std::min(nmax_use, 3);
            CHECK(m + 1 >= 1 && m + 1 <= 16, "T_verify bounds");
            if (room == 0) CHECK(m == 0 && m + 1 == 1, "room=0 must yield m=0 T_verify=1");
        }
    }
}

static void test_stepper_equiv() {
    // Streaming gate must exactly match the batch gate for every prefix/threshold.
    struct Case { float q[8]; int n; ConfThresholds th; };
    ConfThresholds def{};
    ConfThresholds strict{};
    strict.theta_step = 0.6f; strict.theta_chain = 0.2f; strict.theta_bail = 0.3f;
    Case cases[] = {
        {{0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f}, 7, def},
        {{0.10f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f}, 7, def},
        {{0.15f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f}, 7, def},
        {{0.5f, 0.5f, 0.5f, 0.7f, 0.7f, 0.7f, 0.7f, 0.7f}, 7, def},
        {{0.5f, 0.5f, 0.5f, 0.6f, 0.9f, 0.9f, 0.9f, 0.9f}, 7, def},
        {{std::nanf(""), 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f}, 7, def},
        {{1.5f, 1.5f, 1.5f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f}, 7, def},
        {{0.4f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f}, 7, strict},
        {{0.9f, 0.7f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f}, 7, strict},
        {{0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f}, 0, def},
        {{0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f}, 1, def},
    };
    for (const auto& c : cases) {
        bool bbail = false;
        const int bm = gate_draft_length(c.q, c.n, c.th, &bbail);
        GateStepper st(c.th);
        int sm = 0;
        for (int r = 0; r < c.n; ++r) {
            if (st.step(c.q[r])) ++sm;
            else break;
        }
        CHECK(sm == bm && st.kept() == bm && st.bail() == bbail,
              "stepper/batch mismatch n=%d batch=%d/%d stepper=%d/%d/%d",
              c.n, bm, bbail ? 1 : 0, sm, st.bail() ? 1 : 0, st.kept());
    }

    // Deterministic pseudo-random sweep: 2000 sequences, default + strict th.
    uint32_t seed = 0x5eed1234u;
    auto rnd = [&]() -> float {
        seed = seed * 1664525u + 1013904223u;
        return (float)((seed >> 8) & 0xFFFFFFu) / (float)0x1000000u;
    };
    for (int t = 0; t < 2000; ++t) {
        float q[8];
        const int n = 1 + (int)(rnd() * 7.0f);
        for (int i = 0; i < 8; ++i) q[i] = rnd();
        // Bias some sequences toward passes so every m in 0..7 is exercised.
        if (t % 3 == 0) for (int i = 0; i < 8; ++i) q[i] = 0.55f + 0.45f * rnd();
        if (t % 5 == 0) for (int i = 0; i < 8; ++i) q[i] = 0.05f + 0.7f * rnd();
        const ConfThresholds& th = (t % 2 == 0) ? def : strict;
        bool bbail = false;
        const int bm = gate_draft_length(q, n, th, &bbail);
        GateStepper st(th);
        int sm = 0;
        for (int r = 0; r < n; ++r) {
            if (st.step(q[r])) ++sm;
            else break;
        }
        if (!(sm == bm && st.kept() == bm && st.bail() == bbail)) {
            CHECK(false, "random stepper/batch mismatch t=%d n=%d bm=%d sm=%d", t, n, bm, sm);
            break;
        }
        ++g_pass;
    }
    CHECK(true, "random sweep done");

    // After a reject, later step() calls must keep returning false (stopped).
    {
        GateStepper st(def);
        CHECK(st.step(0.5f), "r0 kept");
        CHECK(st.step(0.1f) == false, "r1 step miss");
        CHECK(st.stopped(), "stopped flag set");
    }
    // Greedy override thresholds: looser margin gate keeps more drafts on greedy
    // while invalid override cleanly falls back to the base IRIS_DFLASH_CONF_MIN.
    {
        ConfThresholds base{};
        CHECK(parse_conf_thresholds("0.20,0.08,0.12", base), "parse base");
        ConfThresholds greedy = base;
        CHECK(parse_conf_thresholds("0.08,0.02,0.05", greedy), "parse greedy override");
        const float margins[4] = {0.35f, 0.25f, 0.25f, 0.25f}; // conf ~0.295, 0.221, 0.221, 0.221
        float confs[4];
        for (int i = 0; i < 4; ++i) confs[i] = margin_to_conf(margins[i]);
        bool b_base = false, b_greedy = false;
        const int m_base = gate_draft_length(confs, 4, base, &b_base);
        const int m_greedy = gate_draft_length(confs, 4, greedy, &b_greedy);
        CHECK(m_greedy > m_base && m_greedy == 2 && !b_greedy,
              "looser greedy conf override should keep longer draft prefix (base=%d greedy=%d)", m_base, m_greedy);
        ConfThresholds bad = base;
        if (!parse_conf_thresholds("bad,values", bad)) bad = base;
        CHECK(near(bad.theta_step, base.theta_step, 1e-6) && near(bad.theta_chain, base.theta_chain, 1e-6) &&
              near(bad.theta_bail, base.theta_bail, 1e-6), "invalid greedy override must fall back to base conf_th");
    }
}

int main() {
    test_parse();
    test_gate_sampled();
    test_stepper_equiv();
    test_margin_conf();
    test_ema();
    std::printf("dflash_adaptive CPU tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
