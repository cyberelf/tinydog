#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>

#include "params.hpp"

namespace tinydog {
// Store the mean features of the previous windows, never the waveform.
struct TimeHead {
    uint8_t history[kHistory][kChannels];
    uint8_t current[(kHistory + 6) * kChannels];
    int filled = 0;
    void reset() { filled = 0; }

    float score(const int8_t *emb) {
        constexpr int n = sizeof(current);
        constexpr int h = kChannels;
        for (int i = 0; i < 6 * h; ++i)
            current[i] = int(emb[i]) + 128;
        uint8_t mean[h];
        for (int i = 0; i < h; ++i) {
            int sum = 3;
            for (int j = 0; j < 6; ++j)
                sum += current[j * h + i];
            mean[i] = uint8_t(sum / 6);
        }
        for (int i = 0; i < kHistory; ++i)
            memcpy(current + (6 + i) * h, i < kHistory - filled ? mean : history[i], h);
        // Avoid reading the unused part of the history on a cold start.
        const int keep = std::min(filled, kHistory - 1);
        if (keep)
            memmove(history[kHistory - 1 - keep], history[kHistory - keep], keep * h);
        memcpy(history[kHistory - 1], mean, h);
        filled = keep + 1;
        float z[7] = {};
        for (int i = 0; i < 96; ++i) {
            int32_t dot = 0;
            const auto *row = kDense + n * i;
            for (int j = 0; j < n; ++j)
                dot += int32_t(row[j]) * current[j];
            const float act = std::max(0.f, dot * kScale[i] + kBias[i]);
            for (int k = 0; k < 7; ++k)
                z[k] += act * kOut[k * 96 + i];
        }
        for (int k = 0; k < 7; ++k)
            z[k] = z[k] * kOutScale[k] + kOutBias[k];
        float peak = z[1], sum = 0;
        for (int k = 1; k < 7; ++k) {
            peak = std::max(peak, z[k]);
            sum += z[k];
        }
        return .70f * z[0] + .30f * (.75f * peak + .25f * (sum / 6));
    }
};
static_assert(sizeof kDense == 96 * (6 + kHistory) * kChannels, "context size");
} // namespace tinydog
