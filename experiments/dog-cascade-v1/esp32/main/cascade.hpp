#pragma once
#include "gate.h"
#include "frontend.hpp"
#include "profile.hpp"
#ifndef DOG_RECALL
#define DOG_RECALL 990
#endif
#define DOG_CUT_HELPER(a, b) a##b
#define DOG_CUT(a, b) DOG_CUT_HELPER(a, b)
#if DOG_RAW
constexpr int kPass = DOG_CUT(PCM_CUT_, DOG_RECALL);
#else
constexpr int kPass = DOG_CUT(MEL_CUT_, DOG_RECALL);
#endif
// One stream, no heap allocation. Call reset() after a gap.
class Cascade {
    Frontend front;
    Gate gate;
#if DOG_RAW
    int16_t history[2][8000];
    int slot = 0, index = 0;
    bool warm = false;
    void consume(int part) {
        for (int16_t x : history[part])
            front.push(x);
    }
#else
    int blocks = 0;
#endif
  public:
    void init() {
        front.init();
        reset();
    }
    void reset() {
        front.reset();
        gate_reset(&gate);
#if DOG_RAW
        slot = index = 0;
        warm = false;
#else
        blocks = 0;
#endif
    }
    // -1 = waiting, 0 = rejected without neural evaluation, 1 = valid input for Invoke.
    int feed(const int16_t pcm[320], int8_t *dst, int &score) {
#if DOG_RAW
        memcpy(history[slot] + 320 * index, pcm, 320 * sizeof(int16_t));
        int ready = gate_push(&gate, pcm, &score);
        if (++index == 25) {
            slot ^= 1;
            index = 0;
        }
        if (!ready)
            return -1;
        if (score < kPass) {
            warm = false;
            return 0;
        }
        // On a cold restart reconstitute the previous half from the ring.
        if (!warm) {
            front.reset();
            consume(slot);
        }
        consume(slot ^ 1);
        warm = true;
        front.input(dst, 0.007843137718737125f, -1, Mode::level);
        return 1;
#else
        for (int j = 0; j < 320; j++)
            front.push(pcm[j]);
        if (++blocks < 50)
            return -1;
        blocks = 25;
        front.input(dst, 0.007843137718737125f, -1, Mode::level);
        score = gate_score(&gate, dst);
        return score >= kPass;
#endif
    }
};
struct Decision {
    int neural;
    int fixed;
    int fused;
};
inline Decision decide(int score, const int8_t logits[5]) {
    int mx = -128, sum = 0;
    float total = 0.f;
    for (int i = 0; i < 5; i++) {
        const int v = logits[i];
        sum += v;
        mx = std::max(mx, v);
        total += (v - kZero) * kScale;
    }
    int z = 15 * mx + sum;
    const float legacy = (mx - kZero) * kScale * .75f + .25f * total / 5.f;
    int fixed = kIntegerCut ? int(z >= kCutQ) : int(legacy >= kThreshold);
    // The two-score rule is only calibrated for DOG_RECALL=990.
    int fused = DOG_RECALL == 990 ? int(32 * z + score * (DOG_RAW ? kRawAlpha : kMelAlpha) >=
                                        (DOG_RAW ? kRawCut : kMelCut))
                                  : -1;
    return {z, fixed, fused};
}
