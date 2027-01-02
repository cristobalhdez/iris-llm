#pragma once
// Opt-in IRIS_DFLASH_ADAPTIVE_NMAX=1 (default OFF) support math for iris-serve.
// Pure CPU header, no Vulkan dependencies: included by src/serve.cpp and by the
// standalone CPU unit test scripts/test_dflash_adaptive.cpp.
//
// Contract (target-lossless):
//   * The gate/EMA below read ONLY draft-side confidence qmax[r] (max p of the
//     draft distribution q_r; on the greedy path a monotone confidence proxy
//     built from the draft logit margin) BEFORE the target verify forward().
//     They never look at target logits, so shortening the draft suffix only
//     changes how many speculative tokens are verified (m in {0, 1..nmax}); the
//     rejection/residual sampler (sampled) and accept/argmax logic (greedy)
//     stay exact. Truncating a draft prefix is identical to running with a
//     smaller per-cycle nmax.
//   * The rolling 8-cycle EMA cap (nmax_ema in {2, 4, 7}) is applied *before*
//     the draft lm_head rows are produced (pre-lm_head) and only affects the
//     next cycle's draft count, never the current cycle's target distribution.
//
// Hook for Decode R1 (IRIS_GPU_SPEC_SAMPLE=1): R1 writes per-row q_max in the
// tiny spec output (outw[r*3 + 2]); feed those floats into gate_draft_length()
// instead of computing max_p on the CPU SampleDist. The boundary is row-index
// based (qmax[r] = confidence of draft r) so both paths share identical
// gating/EMA logic (R1 can early-bail after row 0 when qmax[0] < theta_bail).

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace iris_dflash_adaptive {

// Defaults: theta_step = 0.20, theta_chain = 0.08, theta_bail = 0.12.
struct ConfThresholds {
    float theta_step  = 0.20f;  // min per-draft confidence qmax_r
    float theta_chain = 0.08f;  // min cumulative confidence prod(qmax_0..r)
    float theta_bail  = 0.12f;  // qmax_0 below this -> immediate m=0 bailout
};

// Parse IRIS_DFLASH_CONF_MIN="theta_step,theta_chain,theta_bail".
// Strict: exactly 3 finite floats, each in (0, 1]; surrounding spaces/tabs are
// tolerated. Returns false on any garbage (caller warns and uses defaults).
inline bool parse_conf_thresholds(const char* raw, ConfThresholds& out) {
    out = ConfThresholds{};
    if (!raw || raw[0] == '\0') return true;
    float v[3] = {0.0f, 0.0f, 0.0f};
    const char* p = raw;
    for (int i = 0; i < 3; ++i) {
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '\0') return false;
        errno = 0;
        char* end = nullptr;
        const float x = std::strtof(p, &end);
        if (end == p || errno != 0 || !std::isfinite(x) || !(x > 0.0f) || x > 1.0f) return false;
        v[i] = x;
        p = end;
        while (*p == ' ' || *p == '\t') ++p;
        if (i < 2) {
            if (*p != ',') return false;
            ++p;
        } else if (*p != '\0') {
            return false;
        }
    }
    out.theta_step = v[0];
    out.theta_chain = v[1];
    out.theta_bail = v[2];
    return true;
}

// Returns m in [0, n], the number of draft rows to keep for this cycle.
//   *bail is set true only when qmax[0] < theta_bail (the caller takes the
//   m=0 T=1 scalar-verify bailout). NaN/negative qmax are treated as 0
//   (conservative, fail-closed). The relation is a strict prefix: once a row
//   misses, no later row is kept.
inline int gate_draft_length(const float* qmax, int n, const ConfThresholds& th, bool* bail) {
    if (bail) *bail = false;
    if (!qmax || n <= 0) return 0;
    auto conf = [qmax](int r) -> float {
        float q = qmax[r];
        if (!std::isfinite(q) || q < 0.0f) return 0.0f;
        if (q > 1.0f) return 1.0f;
        return q;
    };
    const float q0 = conf(0);
    if (q0 < th.theta_bail) {
        if (bail) *bail = true;
        return 0;
    }
    double chain = 1.0;
    int m = 0;
    for (int r = 0; r < n; ++r) {
        const float qr = conf(r);
        chain *= (double)qr;
        if (qr >= th.theta_step && chain >= (double)th.theta_chain) m = r + 1;
        else break;
    }
    return m;
}

// Streaming form of gate_draft_length(): feed draft-row confidence qmax_r in
// order (r = 0, 1, ...) and stop at the first step() == false. The number of
// rows that returned true is exactly gate_draft_length(qmax, n, th, &bail) for
// the same prefix (verified by scripts/test_dflash_adaptive.cpp). This lets the
// serve loops break immediately on the first miss without computing later draft
// rows. The batch form above remains the hook for Decode R1's GPU outw q_max[].
class GateStepper {
public:
    explicit GateStepper(const ConfThresholds& th) : th_(th) {}

    bool step(float qmax_r) {
        float q = qmax_r;
        if (!std::isfinite(q) || q < 0.0f) q = 0.0f;
        else if (q > 1.0f) q = 1.0f;
        if (index_ == 0) {
            conf0_ = q;
            bail_ = (q < th_.theta_bail);
            if (bail_) {
                stopped_ = true;
                ++index_;
                return false;
            }
        }
        chain_ *= (double)q;
        const bool keep = (q >= th_.theta_step && chain_ >= (double)th_.theta_chain);
        ++index_;
        if (keep) ++kept_;
        else stopped_ = true;
        return keep;
    }
    bool stopped() const { return stopped_; }
    bool bail() const { return bail_; }
    float conf0() const { return conf0_; }
    int kept() const { return kept_; }

private:
    ConfThresholds th_;
    double chain_ = 1.0;
    int index_ = 0;
    int kept_ = 0;
    bool stopped_ = false;
    bool bail_ = false;
    float conf0_ = 0.0f;
};

// Greedy path: draft logit margin = max1 - max2 (>= 0, 0 on an exact tie).
// Map it onto a probability-peak-equivalent confidence in [0, 1) so the same
// thresholds apply: conf(margin) = 1 - exp(-margin) (0 at a tie, -> 1 for
// large margins). Non-finite/negative margins map to 0 (conservative).
inline float margin_to_conf(float margin) {
    if (!std::isfinite(margin) || margin <= 0.0f) return 0.0f;
    if (margin > 30.0f) return 1.0f;
    float c = 1.0f - std::exp(-margin);
    if (c < 0.0f) return 0.0f;
    if (c > 1.0f) return 1.0f;
    return c;
}

// Rolling 8-cycle EMA cap on accepted drafts per cycle. The cap is one of
// {2, 4, 7} and is used as a pre-lm_head upper bound for the next cycle.
//
// Collapse / recovery invariant (P1): the promotion thresholds are strictly
// below the maximum accepted count achievable at the lower cap:
//   * at cap 2 a fully accepted cycle yields 2 accepted (> kPromote4 = 1.10),
//   * at cap 4 a fully accepted cycle yields 4 accepted (> kPromote7 = 2.05).
// So when a deterministic span returns after a low-confidence collapse, the
// EMA is guaranteed to cross the next threshold in a bounded number of cycles
// and recover 2 -> 4 -> 7; there is no permanent lock-in at nmax_ema = 2.
// In addition, a one-shot probe cycle at cap 4 is scheduled every
// kProbeAfterStuck cycles spent at the floor cap so acceptance is re-measured
// even when EMA dynamics alone stay below kPromote4.
class NmaxEma {
public:
    static constexpr int kWindow = 8;             // EMA time constant (alpha = 1/8)
    static constexpr double kAlpha = 1.0 / (double)kWindow;
    static constexpr int kInitialCap = 4;         // cold-start cap (matches baseline default nmax=4)
    static constexpr double kPromote4 = 1.10;     // < 2.0 (max accepted at cap 2)
    static constexpr double kPromote7 = 2.05;     // > 2.0 && < 4.0 (p_acc >= ~0.75 at cap 4 unlocks cap 7)
    static constexpr int kProbeAfterStuck = 16;   // floor-2 cycles before a 1-cycle cap-4 probe
    static constexpr int kProbe7AfterStuck = 8;   // cap-4 cycles before a 1-cycle cap-7 probe

    // Bias-corrected EMA of accepted-drafts-per-cycle.
    double ema() const {
        if (samples_ <= 0) return 0.0;
        const double corr = 1.0 - std::pow(1.0 - kAlpha, (double)samples_);
        return corr > 0.0 ? raw_ / corr : 0.0;
    }
    // Cap in {2, 4, 7} derived from the EMA alone (starts at kInitialCap=4 before sample 1).
    int ema_cap() const {
        if (samples_ <= 0) return kInitialCap;
        const double e = ema();
        if (e >= kPromote7) return 7;
        if (e >= kPromote4) return 4;
        return 2;
    }
    // Pre-lm_head cap for the next cycle, clamped to [0, ceiling]. A pending
    // probe is consumed here (only when ceiling allows the probe target).
    int cap_for_cycle(int ceiling) {
        int cap = ema_cap();
        probe_this_cycle_ = false;
        if (cap <= 2 && probe_pending_ && ceiling >= 4) {
            cap = 4;
            probe_this_cycle_ = true;
            probe_pending_ = false;
        } else if (cap == 4 && probe7_pending_ && ceiling >= 7) {
            cap = 7;
            probe_this_cycle_ = true;
            probe7_pending_ = false;
        }
        if (ceiling >= 0 && cap > ceiling) cap = ceiling;
        if (cap < 0) cap = 0;
        return cap;
    }
    bool probe_this_cycle() const { return probe_this_cycle_; }
    int samples() const { return samples_; }
    double raw_ema() const { return raw_; }
    int probes_scheduled() const { return probes_scheduled_; }

    // Update with the cycle that just finished. accepted is the number of
    // accepted draft tokens (0..m). A policy bailout contributes 0, and the
    // bias-corrected EMA recovers as soon as acceptance returns. cap_used is
    // the pre-lm_head cap returned by cap_for_cycle() for that cycle.
    void note_cycle(int cap_used, int accepted) {
        if (accepted < 0) accepted = 0;
        ++samples_;
        raw_ = (1.0 - kAlpha) * raw_ + kAlpha * (double)accepted;
        const int base = ema_cap();
        if (cap_used <= 2 && base <= 2) {
            stuck4_ = 0;
            probe7_pending_ = false;
            if (probe_this_cycle_) {
                stuck_ = 0;  // probe cycle already re-measured
            } else if (++stuck_ >= kProbeAfterStuck) {
                probe_pending_ = true;
                stuck_ = 0;
                ++probes_scheduled_;
            }
        } else if (base == 4 && cap_used <= 4) {
            stuck_ = 0;
            probe_pending_ = false;
            if (probe_this_cycle_) {
                stuck4_ = 0;
            } else if (++stuck4_ >= kProbe7AfterStuck) {
                probe7_pending_ = true;
                stuck4_ = 0;
                ++probes_scheduled_;
            }
        } else {
            stuck_ = 0;
            stuck4_ = 0;
            if (base >= 7) probe7_pending_ = false;
        }
    }

private:
    double raw_ = 0.0;
    int samples_ = 0;
    int stuck_ = 0;
    int stuck4_ = 0;
    bool probe_pending_ = false;
    bool probe7_pending_ = false;
    bool probe_this_cycle_ = false;
    int probes_scheduled_ = 0;
};

}  // namespace iris_dflash_adaptive
