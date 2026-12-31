#include "dog.h"
/* One frame contains 320 PCM samples at 16 kHz. No floating point. */
#include <stdint.h>
typedef uint8_t U;
typedef int16_t I;
static inline int mag(int v) { return v < 0 ? -v : v; }
static inline int log8(unsigned v) {
    unsigned a = v | 1u;
    int k = 31 - __builtin_clz(a);
    return 8 * k + (int)((a << (31 - k)) >> 28) - 8;
}
static inline int lagval(const I *x, int lag, unsigned energy) {
    unsigned delta = 0;
    for (int i = lag; i < 320; i++)
        delta += mag((int)x[i] - x[i - lag]);
    return (int)(delta * 120u / energy);
}
/* Saturating, bounded expression-tree primitives. Inputs and outputs in [0,255]. */
static inline int op(int kind, int a, int b) {
    switch (kind) {
    case 0:
        return (a + b) >> 1;
    case 1:
        return mag(a - b);
    case 2:
        return a < b ? a : b;
    case 3:
        return a > b ? a : b;
    case 4:
        return a > b ? a - b : 0;
    case 5:
        return (a * b) >> 8;
    case 6:
        return (256 + a - b) >> 1;
    case 7:
        return a + b > 255 ? 255 : a + b;
    case 8:
        return (255 * a) / (1 + a + b);
    default:
        return a > b ? b : a; /* min */
    }
}
static const U lags[] = {1, 3, 5, 6, 7, 8, 10, 12, 14, 17, 23, 24, 27, 44};
#ifndef BARK_PROGRAM
#define BARK_PROGRAM
/* One rule tests d feature bytes, then adds a signed byte at the resulting index.
   Layout: d pairs (feature, strict upper cut), then 2^d signed votes. */
static int execute(const U *x, const U *rules, int n, int depth) {
    int score = 0;
    for (int i = 0; i < n; i++) {
        int k = 0;
        for (int j = 0; j < depth; j++) {
            k = 2 * k + (x[rules[0]] > rules[1]);
            rules += 2;
        }
        score += (int8_t)rules[k];
        rules += (1 << depth);
    }
    return score;
}
#endif
static const U wrules[] = {
    29,  99,  31, 44,  224, 254, 7,   32, 9,   44,  31,  39,  228, 255, 9,   27, 9,   36,  9,
    60,  238, 0,  4,   30,  26,  117, 4,  50,  229, 241, 247, 19,  28,  97,  31, 34,  235, 252,
    2,   17,  21, 153, 29,  123, 238, 8,  7,   20,  21,  157, 27,  81,  240, 1,  0,   18,  28,
    111, 35,  61, 246, 19,  11,  22,  31, 31,  34,  14,  247, 236, 12,  248, 9,  59,  22,  227,
    249, 19,  14, 24,  27,  90,  4,   49, 236, 250, 236, 12,  21,  152, 14,  40, 237, 253, 251,
    10,  31,  52, 6,   90,  248, 10,  10, 18,  27,  59,  3,   140, 243, 246, 14, 255};

enum { N = 10, WC = 14, WD = 2 };
void dog_reset(Dog *d) {
    d->pos = 0;
    d->block = 0;
    d->ready = 0;
}
int dog_feed(Dog *d, const int16_t pcm[320], int *raw) {
    U y[N];
    U f[37];
    unsigned energy = 1;
    int peak = 0;
    for (int i = 0; i < 320; i++) {
        int a = mag(pcm[i]);
        energy += a;
        if (a > peak)
            peak = a;
    }
    for (int i = 0; i < 14; i++)
        f[i] = (U)lagval(pcm, lags[i], energy);
    f[14] = (U)log8(energy);
    f[15] = (U)(log8(energy) - log8((unsigned)peak + 1));
    f[16] = (U)(log8((unsigned)peak + 1));
    f[17] = 62;
    f[18] = 121;
    f[19] = (U)op(2, f[1], f[18]);
    f[20] = (U)op(0, f[0], f[19]);
    f[21] = (U)op(3, f[2], f[4]);
    f[22] = (U)op(1, f[20], f[21]);
    f[23] = (U)op(3, f[3], f[6]);
    f[24] = (U)op(1, f[6], f[10]);
    f[25] = (U)op(6, f[0], f[24]);
    f[26] = (U)op(4, f[23], f[25]);
    f[27] = (U)op(4, f[2], f[0]);
    f[28] = (U)op(2, f[10], f[13]);
    f[29] = (U)op(1, f[8], f[28]);
    f[30] = (U)op(0, f[27], f[29]);
    f[31] = (U)op(8, f[0], f[17]);
    f[32] = (U)op(2, f[31], f[5]);
    f[33] = (U)op(2, f[32], f[9]);
    f[34] = (U)op(2, f[33], f[12]);
    f[35] = (U)op(2, f[34], f[7]);
    f[36] = (U)op(1, f[35], f[4]);
    y[0] = f[0];
    y[1] = f[14];
    y[2] = f[2];
    y[3] = f[11];
    y[4] = f[15];
    y[5] = f[16];
    y[6] = f[22];
    y[7] = f[26];
    y[8] = f[30];
    y[9] = f[36];
    /* Per-half sufficient statistics instead of fifty frame vectors. */
    for (int j = 0; j < N; j++) {
        int i = d->block + j;
        if (!d->pos)
            d->sum[i] = d->lo[i] = d->hi[i] = y[j];
        else {
            d->sum[i] += y[j];
            if (d->lo[i] > y[j])
                d->lo[i] = y[j];
            if (d->hi[i] < y[j])
                d->hi[i] = y[j];
        }
    }
    if (++d->pos < 25)
        return -1;
    d->block ^= N;
    d->pos = 0;
    if (!d->ready) {
        d->ready = d->block;
        return -1;
    }
    U w[N * 4];
    for (int j = 0; j < N; j++) {
        int a = d->lo[j] < d->lo[N + j] ? d->lo[j] : d->lo[N + j];
        int b = d->hi[j] > d->hi[N + j] ? d->hi[j] : d->hi[N + j];
        w[j] = (U)((d->sum[j] + d->sum[N + j]) / 50);
        w[j + N] = (U)a;
        w[j + 2 * N] = (U)b;
        w[j + 3 * N] = (U)(b - a);
    }
    int result = execute(w, wrules, WC, WD);
    if (w[0] <= 4 || w[3 * N + 1] < 2)
        result = -32768;
    if (raw)
        *raw = result;
    return result >= DOG_THRESHOLD;
}
