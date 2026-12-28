#pragma once
// Own sampler: temperature, top-k, top-p, min-p, repeat_penalty, deterministic seed.
#include <vector>
#include <random>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <unordered_set>

namespace iris {

struct SampleParams {
    float temp = 0.6f;
    float top_p = 0.95f;
    int top_k = 50;
    float min_p = 0.05f;
    float repeat_penalty = 1.0f;
    int repeat_last_n = 64;
    uint64_t seed = 1234;
};

// Wave14-A (opt-in IRIS_DFLASH_SAMPLED=1): discrete distribution over the kept
// top-k/top-p/min-p candidates. p[i] is the temperature-normalized probability
// exp((logit_i - mx) / temp) / s2, so sum(p) == 1 exactly as consumed by
// sample_from(). Built by Sampler::dist(); never touches the RNG state.
struct SampleDist {
    std::vector<int32_t> ids;
    std::vector<float> p;
};

class Sampler {
public:
    SampleParams p;
    std::mt19937_64 rng;
    std::vector<float> buf;
    std::vector<std::pair<float, int32_t>> cand;
    std::vector<float> probs;

    explicit Sampler(const SampleParams& pp) : p(pp), rng(pp.seed) {}

    int32_t sample(const float* logits, int vocab, const std::vector<int32_t>& recent) {
        if (vocab <= 0 || !logits) return -1;
        buf.assign(logits, logits + vocab);
        for (int i = 0; i < vocab; ++i) {
            if (std::isnan(buf[i])) buf[i] = -std::numeric_limits<float>::infinity();
        }
        if (std::isfinite(p.repeat_penalty) && p.repeat_penalty > 0.0f && p.repeat_penalty != 1.0f && p.repeat_last_n > 0) {
            size_t n = recent.size();
            size_t win = (size_t)p.repeat_last_n;
            size_t start = win < n ? n - win : 0;
            std::unordered_set<int32_t> seen;
            seen.reserve((n - start) * 2u + 1u);
            for (size_t i = start; i < n; ++i) {
                int32_t t = recent[i];
                if (t >= 0 && t < vocab && seen.insert(t).second) {
                    float& v = buf[t];
                    if (std::isfinite(v)) {
                        if (v > 0) v /= p.repeat_penalty; else v *= p.repeat_penalty;
                        if (std::isnan(v)) v = -std::numeric_limits<float>::infinity();
                        else if (!std::isfinite(v)) v = (v > 0.0f) ? FLT_MAX : -FLT_MAX;
                    }
                }
            }
        }
        int k = (p.top_k > 0 && p.top_k < vocab) ? p.top_k : vocab;
        cand.resize(vocab);
        for (int i = 0; i < vocab; ++i) cand[i] = {buf[i], (int32_t)i};
        auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) { return a.first > b.first; };
        if (k < vocab) std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), cmp);
        else std::sort(cand.begin(), cand.end(), cmp);

        float mx = cand[0].first;
        if (!std::isfinite(mx)) {
            if (mx > 0.0f) {
                int n_inf = 0;
                while (n_inf < k && cand[n_inf].first == mx) ++n_inf;
                if (!(p.temp > 0.0f) || !std::isfinite(p.temp) || n_inf <= 1) return cand[0].second;
                int idx = std::min(n_inf - 1, (int)(uniform01() * (double)n_inf));
                return cand[idx].second;
            }
            return cand[0].second; // all -INFINITY / masked
        }

        probs.resize(k);
        double s = 0.0;
        for (int i = 0; i < k; ++i) {
            double e = std::exp((double)(cand[i].first - mx));
            probs[i] = (float)e;
            s += e;
        }
        for (int i = 0; i < k; ++i) probs[i] = (float)(probs[i] / s);

        int keep = k;
        if (p.top_p > 0.0f && p.top_p < 1.0f) {
            float cum = 0.0f;
            for (int i = 0; i < k; ++i) {
                cum += probs[i];
                keep = i + 1;
                if (cum >= p.top_p) break;
            }
        }
        if (p.min_p > 0.0f) {
            float thr = p.min_p * probs[0];
            int keep2 = keep;
            for (int i = 0; i < keep; ++i) {
                if (probs[i] < thr) { keep2 = i; break; }
            }
            if (keep2 < 1) keep2 = 1;
            keep = keep2;
        }
        if (!(p.temp > 0.0f) || !std::isfinite(p.temp) || keep == 1) return cand[0].second;

        double s2 = 0.0;
        for (int i = 0; i < keep; ++i) {
            probs[i] = std::exp((double)((cand[i].first - mx) / p.temp));
            s2 += probs[i];
        }
        double u = (double)(rng() >> 11) * (1.0 / 9007199254740992.0);
        double acc = 0.0;
        int chosen = keep - 1;
        for (int i = 0; i < keep; ++i) {
            acc += probs[i] / s2;
            if (u < acc) { chosen = i; break; }
        }
        return cand[chosen].second;
    }

    // Wave14-A: uniform draw in [0,1) identical in form to the one inside
    // sample() ((rng() >> 11) / 2^53), for rejection-coin flips on the sampled
    // DFlash path. Consumes exactly one rng() word.
    double uniform01() {
        return (double)(rng() >> 11) * (1.0 / 9007199254740992.0);
    }

    // Builds the truncated, temperature-normalized distribution over the same
    // candidate set sample() would keep (repeat_penalty -> top-k sort ->
    // top-p -> min-p), with p[i] = exp((logit_i - mx) / temp) / s2 so that
    // sum(p) == 1. For temp <= 0 (or a single survivor) it degenerates to a
    // one-hot over the argmax. Consumes NO RNG state, so interleaving dist()
    // calls does not perturb sample()-only sequences.
    SampleDist dist(const float* logits, int vocab, const std::vector<int32_t>& recent) {
        SampleDist d;
        if (vocab <= 0 || !logits) return d;
        buf.assign(logits, logits + vocab);
        for (int i = 0; i < vocab; ++i) {
            if (std::isnan(buf[i])) buf[i] = -std::numeric_limits<float>::infinity();
        }
        if (std::isfinite(p.repeat_penalty) && p.repeat_penalty > 0.0f && p.repeat_penalty != 1.0f && p.repeat_last_n > 0) {
            size_t n = recent.size();
            size_t win = (size_t)p.repeat_last_n;
            size_t start = win < n ? n - win : 0;
            std::unordered_set<int32_t> seen;
            seen.reserve((n - start) * 2u + 1u);
            for (size_t i = start; i < n; ++i) {
                int32_t t = recent[i];
                if (t >= 0 && t < vocab && seen.insert(t).second) {
                    float& v = buf[t];
                    if (std::isfinite(v)) {
                        if (v > 0) v /= p.repeat_penalty; else v *= p.repeat_penalty;
                        if (std::isnan(v)) v = -std::numeric_limits<float>::infinity();
                        else if (!std::isfinite(v)) v = (v > 0.0f) ? FLT_MAX : -FLT_MAX;
                    }
                }
            }
        }
        int k = (p.top_k > 0 && p.top_k < vocab) ? p.top_k : vocab;
        cand.resize(vocab);
        for (int i = 0; i < vocab; ++i) cand[i] = {buf[i], (int32_t)i};
        auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) { return a.first > b.first; };
        if (k < vocab) std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), cmp);
        else std::sort(cand.begin(), cand.end(), cmp);

        float mx = cand[0].first;
        if (!std::isfinite(mx)) {
            if (mx > 0.0f) {
                int n_inf = 0;
                while (n_inf < k && cand[n_inf].first == mx) ++n_inf;
                if (!(p.temp > 0.0f) || !std::isfinite(p.temp) || n_inf <= 1) {
                    d.ids.push_back(cand[0].second);
                    d.p.push_back(1.0f);
                } else {
                    float w = 1.0f / (float)n_inf;
                    d.ids.resize(n_inf);
                    d.p.assign(n_inf, w);
                    for (int i = 0; i < n_inf; ++i) d.ids[i] = cand[i].second;
                }
            } else {
                d.ids.push_back(cand[0].second);
                d.p.push_back(1.0f);
            }
            return d;
        }

        probs.resize(k);
        double s = 0.0;
        for (int i = 0; i < k; ++i) {
            double e = std::exp((double)(cand[i].first - mx));
            probs[i] = (float)e;
            s += e;
        }
        for (int i = 0; i < k; ++i) probs[i] = (float)(probs[i] / s);

        int keep = k;
        if (p.top_p > 0.0f && p.top_p < 1.0f) {
            float cum = 0.0f;
            for (int i = 0; i < k; ++i) {
                cum += probs[i];
                keep = i + 1;
                if (cum >= p.top_p) break;
            }
        }
        if (p.min_p > 0.0f) {
            float thr = p.min_p * probs[0];
            int keep2 = keep;
            for (int i = 0; i < keep; ++i) {
                if (probs[i] < thr) { keep2 = i; break; }
            }
            if (keep2 < 1) keep2 = 1;
            keep = keep2;
        }
        if (!(p.temp > 0.0f) || !std::isfinite(p.temp) || keep == 1) {
            d.ids.push_back(cand[0].second);
            d.p.push_back(1.0f);
            return d;
        }
        double s2 = 0.0;
        for (int i = 0; i < keep; ++i) {
            probs[i] = std::exp((double)((cand[i].first - mx) / p.temp));
            s2 += probs[i];
        }
        d.ids.resize(keep);
        d.p.resize(keep);
        for (int i = 0; i < keep; ++i) {
            d.ids[i] = cand[i].second;
            d.p[i] = (float)(probs[i] / s2);
        }
        return d;
    }

    // Samples one id from a dist()-produced SampleDist with the same uniform
    // draw convention as sample() ((rng() >> 11) / 2^53, one word per call).
    // Never called with an empty distribution by the DFlash path (guarded in
    // serve.cpp); the last entry is the overflow bucket, exactly like sample().
    int32_t sample_from(const SampleDist& d) {
        if (d.ids.empty()) return -1;
        double u = uniform01();
        double acc = 0.0;
        int chosen = (int)d.ids.size() - 1;
        for (int i = 0; i < (int)d.ids.size(); ++i) {
            acc += d.p[i];
            if (u < acc) { chosen = i; break; }
        }
        return d.ids[chosen];
    }
};

} // namespace iris
