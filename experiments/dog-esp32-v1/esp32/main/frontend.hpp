#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace tinydog {
// 16 kHz PCM. Each half-second contributes 48 frames, the last ending at the cut.
// The first 5 ms are skipped independently in each half.
template <int Frames> struct MelStream {
    static_assert(Frames == 48 || Frames == 96);
    float re[512], im[512], w[400], cos512[256], sin512[256];
    struct Weight {
        int lo;
        float top;
    };
    Weight tri[257];
    int16_t pcm[400];
    int8_t ring[Frames][64];
    int fill, start, remaining;

    void reset() {
        start = 0;
        fill = -80;
        remaining = 48;
    }
    void init() {
        constexpr double pi = 3.141592653589793;
        for (int i = 0; i < 400; ++i)
            w[i] = (.5 - .5 * cos(2 * pi * i / 400)) / 32768;
        for (int i = 0; i < 256; ++i) {
            cos512[i] = cos(2 * pi * i / 512);
            sin512[i] = sin(2 * pi * i / 512);
        }
        const double low = log1p(125. / 700), step = (log1p(7500. / 700) - low) / 65;
        for (int i = 0; i <= 256; ++i) {
            double x = (log1p(16000. * i / (512 * 700)) - low) / step - 1;
            tri[i] = {int(floor(x)), float(x - floor(x))};
        }
        reset();
    }
    void frame() {
        for (int i = 0; i < 400; ++i)
            re[i] = w[i] * pcm[i];
        std::fill(re + 400, re + 512, 0.f);
        std::fill(im, im + 512, 0.f);
        for (int i = 1, j = 0; i < 512; ++i) {
            int b = 256;
            for (; j & b; b >>= 1)
                j ^= b;
            j ^= b;
            if (i < j)
                std::swap(re[i], re[j]);
        }
        for (int n = 2; n <= 512; n *= 2)
            for (int base = 0; base < 512; base += n)
                for (int k = 0; k < n / 2; ++k) {
                    int i = base + k, j = i + n / 2, t = k * 512 / n;
                    float x = cos512[t] * re[j] + sin512[t] * im[j];
                    float y = cos512[t] * im[j] - sin512[t] * re[j];
                    re[j] = re[i] - x;
                    im[j] = im[i] - y;
                    re[i] += x;
                    im[i] += y;
                }
        float mel[64] = {};
        for (int i = 0; i <= 256; ++i) {
            float x = sqrtf(re[i] * re[i] + im[i] * im[i]);
            int j = tri[i].lo;
            if (j >= 0 && j < 64)
                mel[j] += x * (1 - tri[i].top);
            if (j >= -1 && j < 63)
                mel[j + 1] += x * tri[i].top;
        }
        for (int j = 0; j < 64; ++j)
            ring[start][j] = int8_t(lrintf(logf(mel[j] + .001f) * 16));
        start = (start + 1) % Frames;
    }
    bool push(int16_t sample) {
        if (fill < 0) {
            ++fill;
            return false;
        }
        pcm[fill++] = sample;
        if (fill != 400)
            return false;
        frame();
        memmove(pcm, pcm + 160, 240 * sizeof(*pcm));
        fill = 240;
        if (--remaining)
            return false;
        remaining = 48;
        fill = -80;
        return true;
    }
    const int8_t *latest_half(int i) const { return ring[(start + Frames - 48 + i) % Frames]; }
    void read(int8_t *out) const {
        for (int i = 0; i < Frames; ++i)
            memcpy(out + i * 64, ring[(start + i) % Frames], 64);
    }
};
// The offline extractor reads full windows. On the device the older half
// has already been encoded and does not need storage in the Mel ring.
using HalfStream = MelStream<96>;
} // namespace tinydog
