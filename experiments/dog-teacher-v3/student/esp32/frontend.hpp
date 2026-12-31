#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace tiny_dog {
// Streaming Hann + 512-point FFT. Power and log-mel normalization match audio_data.py.
enum class Mode { level, volume, mel, local, edge, clean, focus, norm, flank };
class Frontend {
    float re[512], im[512], window[512], edge[66], cosine[256], sine[256];
    float mel[49][64];
    int16_t pcm[512];
    int fill = 0, write = 0, ready = 0;
    void frame() {
        for (int i = 0; i < 512; ++i) {
            re[i] = pcm[i] * (1.0f / 32768) * window[i];
            im[i] = 0;
        }
        for (int i = 1, j = 0; i < 512; ++i) {
            int b = 256;
            for (; j & b; b >>= 1)
                j ^= b;
            j ^= b;
            if (i < j)
                std::swap(re[i], re[j]);
        }
        for (int n = 2; n <= 512; n *= 2) {
            for (int base = 0; base < 512; base += n)
                for (int k = 0; k < n / 2; ++k) {
                    int i = base + k, j = i + n / 2, t = k * 512 / n;
                    float x = cosine[t] * re[j] + sine[t] * im[j];
                    float y = cosine[t] * im[j] - sine[t] * re[j];
                    re[j] = re[i] - x;
                    im[j] = im[i] - y;
                    re[i] += x;
                    im[i] += y;
                }
        }
        for (int i = 0; i <= 256; ++i)
            re[i] = re[i] * re[i] + im[i] * im[i];
        for (int b = 0; b < 64; ++b) {
            float sum = 0, lo = edge[b], mid = edge[b + 1], hi = edge[b + 2];
            float l = 1.f / (mid - lo), r = 1.f / (hi - mid);
            for (int k = int(lo) + 1; k < hi; ++k)
                sum += re[k] * std::min((k - lo) * l, (hi - k) * r);
            mel[write][b] = 10.f * log10f(std::max(sum, 1.e-10f));
        }
        write = (write + 1) % 49;
        if (ready < 49)
            ++ready;
    }

  public:
    void init() {
        constexpr double pi = 3.141592653589793;
        for (int k = 0; k < 512; ++k)
            window[k] = .5 - .5 * cos(2 * pi * k / 511);
        for (int k = 0; k < 256; ++k) {
            cosine[k] = cos(2 * pi * k / 512);
            sine[k] = sin(2 * pi * k / 512);
        }
        for (int k = 0; k < 66; ++k)
            edge[k] = float(
                700 *
                (exp(log(1 + 60. / 700) + (log(1 + 7800. / 700) - log(1 + 60. / 700)) * k / 65) - 1) *
                512 / 16000);
        reset();
    }
    void reset() { fill = write = ready = 0; }
    bool push(int16_t x) {
        pcm[fill++] = x;
        if (fill < 512)
            return false;
        frame();
        memmove(pcm, pcm + 320, 192 * sizeof(*pcm));
        fill = 192;
        return ready == 49;
    }
    void input(int8_t *dst, float scale, int zero, Mode mode) const {
        float peak = -100.f, mean = 0, ss = 0, col[64] = {};
        for (const auto &row : mel)
            for (int k = 0; k < 64; ++k) {
                const float db = row[k];
                peak = std::max(peak, db);
                if (mode == Mode::clean)
                    col[k] += db / 49.f;
                if (mode == Mode::norm) {
                    mean += db;
                    ss += db * db;
                }
            }
        mean /= 49 * 64;
        const float denom = 2.5f + 2 * sqrtf(std::max(0.f, ss / (49 * 64) - mean * mean));
        for (int j = 0; j < 49; ++j) {
            const auto &row = mel[(write + j) % 49];
            float high = -100.f, avg = 0;
            for (float db : row) {
                high = std::max(high, db);
                avg += db / 64.f;
            }
            for (int k = 0; k < 64; ++k) {
                float db = row[k], v = 0;
                switch (mode) {
                case Mode::level:
                    v = (db - (.55f * peak + 9.f)) / 38.f + 1.f;
                    break;
                case Mode::volume:
                    v = (db - 22.f) / 42.f + 1.f;
                    break;
                case Mode::mel:
                    v = 1.f + (db - peak) / 35.f;
                    break;
                case Mode::local:
                    v = 1.f + (db - std::max(peak - 22.f, high)) / 28.f;
                    break;
                case Mode::edge:
                    v = (db - peak + 35.f) / 66.f + (db - avg) / 30.f;
                    break;
                case Mode::clean:
                    v = (db - peak + 35.f) / 52.f + (db - col[k]) / 47.f;
                    break;
                case Mode::focus:
                    v = high > peak - 26.f ? 1.f + (db - peak) / 29.f : 0;
                    break;
                case Mode::norm:
                    v = (db - mean) / denom;
                    break;
                case Mode::flank:
                    v = high > peak - 32.f
                            ? .2f + (db - std::max(peak - 23.f, high)) / 35.f + (db - avg) / 44.f
                            : 0;
                    break;
                }
                int q = int(lrintf(std::max(-1.f, std::min(1.f, v)) / scale)) + zero;
                *dst++ = int8_t(std::max(-128, std::min(q, 127)));
            }
        }
    }
};
}  // namespace tiny_dog
