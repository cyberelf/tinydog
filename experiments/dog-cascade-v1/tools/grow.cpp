// Offline rule generator. Each program is a list of small integer lookup tables.
// Nothing from this translation unit is needed by the embedded target.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
using U = uint8_t;
struct RNG {
    uint32_t state;
    unsigned next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    int below(unsigned lim) { return int((uint64_t(next()) * lim) >> 32); }
};
struct GH {
    float g, h;
    GH &operator+=(GH b) {
        g += b.g;
        h += b.h;
        return *this;
    }
    float gain(float l) const { return g * g / (h + l); }
};
extern "C" void grow(const U *x, const U *y, const float *w, int n, int nf, int depth, int nt,
                     int batch, int try_n, float lr, float reg, int seed, U *out) {
    RNG rng{(uint32_t)seed};
    int nb = 1 << depth, bytes = 2 * depth + nb;
    std::vector<int> total(n, 0), index(batch), cols(nf), node(batch);
    std::vector<GH> stat(batch), hist(256 * nb);
    std::vector<U> bag(batch * nf);
    for (int k = 0; k < nf; k++)
        cols[k] = k;
    for (int i = 0; i < nt; i++) {
        U *code = out + bytes * i;
        for (int j = 0; j < batch; j++)
            index[j] = rng.below(n);
        std::sort(index.begin(), index.end());
        for (int j = 0; j < batch; j++) {
            int a = index[j];
            float p = 1.f / (1.f + std::exp(-total[a] * (1.f / 128.f)));
            stat[j] = {(y[a] - p) * w[a], (p * (1.f - p) + .008f) * w[a]};
            node[j] = 0;
            std::memcpy(&bag[j * nf], &x[a * nf], nf);
        }
        for (int d = 0; d < depth; d++) {
            int groups = 1 << d;
            float best = -1e30f;
            int feature = 0, split = 0;
            GH full[64] = {};
            for (int k = 0; k < batch; k++)
                full[node[k]] += stat[k];
            for (int q = 0; q < try_n; q++) {
                std::swap(cols[q], cols[q + rng.below(nf - q)]);
                int col = cols[q];
                std::memset(hist.data(), 0, groups * 256 * sizeof(GH));
                for (int k = 0; k < batch; k++)
                    hist[bag[k * nf + col] * groups + node[k]] += stat[k];
                GH left[64] = {};
                for (int t = 0; t < 255; t++) {
                    float gain = 0, change = 0;
                    for (int m = 0; m < groups; m++) {
                        GH a = hist[t * groups + m];
                        change += a.h;
                        left[m] += a;
                        GH b = {full[m].g - left[m].g, std::max(0.f, full[m].h - left[m].h)};
                        gain += left[m].gain(reg) + b.gain(reg);
                    }
                    if (change && gain > best) {
                        best = gain;
                        feature = col;
                        split = t;
                    }
                }
            }
            code[2 * d] = feature;
            code[2 * d + 1] = split;
            for (int j = 0; j < batch; j++)
                node[j] = 2 * node[j] + (bag[j * nf + feature] > split);
        }
        GH leaf[64] = {};
        for (int j = 0; j < batch; j++)
            leaf[node[j]] += stat[j];
        for (int p = 0; p < nb; p++) {
            int v = (int)std::round(128.f * lr * leaf[p].g / (leaf[p].h + reg));
            code[2 * depth + p] = U(std::max(-127, std::min(127, v)));
        }
        for (int a = 0; a < n; a++) {
            int m = 0;
            for (int k = 0; k < depth; k++)
                m = 2 * m + (x[a * nf + code[2 * k]] > code[2 * k + 1]);
            total[a] += int8_t(code[2 * depth + m]);
        }
    }
}
