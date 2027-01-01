#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>

#include "params.hpp"

namespace tinydog {
constexpr int kUnits = sizeof(kBias) / sizeof(kBias[0]);
#ifdef TINYDOG_CONTRAST
constexpr int kInputBytes = 48 * 64 * 2;
#else
constexpr int kInputBytes = 48 * 64;
#endif

// The previous half already lives in the state tensor. Center only the new one.
template <typename Front> inline void fill_input(const Front &front, int8_t *out) {
#ifdef TINYDOG_CONTRAST
    int bands[64] = {};
    int sum = 0;
    for (int i = 0; i < 48; ++i) {
        const auto *row = front.latest_half(i);
        for (int j = 0; j < 64; ++j) {
            int v = int(row[j]) + 128;
            bands[j] += v;
            sum += v;
        }
    }
    const int mean = (sum + 1536) / 3072 - 128;
    for (auto &v : bands)
        v = (v + 24) / 48 - 128;
#endif
    for (int i = 0; i < 48; ++i) {
        const auto *row = front.latest_half(i);
        for (int j = 0; j < 64; ++j) {
#ifdef TINYDOG_CONTRAST
            *out++ = kMel[std::clamp(int(row[j]) - mean + 128, 0, 255)];
            *out++ = kMel[std::clamp(int(row[j]) - bands[j] + 128, 0, 255)];
#else
            *out++ = kMel[int(row[j]) + 128];
#endif
        }
    }
}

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
        for (int i = 0; i < kUnits; ++i) {
            int32_t dot = 0;
            const auto *row = kDense + n * i;
            for (int j = 0; j < n; ++j)
                dot += int32_t(row[j]) * current[j];
            const float act = std::max(0.f, dot * kScale[i] + kBias[i]);
            for (int k = 0; k < 7; ++k)
                z[k] += act * kOut[k * kUnits + i];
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
static_assert(sizeof kDense == kUnits * (6 + kHistory) * kChannels, "context size");
} // namespace tinydog
