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
typedef uint32_t W;
static inline int clip(int v) { return v < 0 ? 0 : v > 255 ? 255 : v; }
/* First quadrant of sin, Q12. */
static const I qs[65] = {0,    101,  201,  301,  401,  501,  601,  700,  799,  897,  995,
                         1092, 1189, 1285, 1380, 1474, 1567, 1660, 1751, 1842, 1931, 2019,
                         2106, 2191, 2276, 2359, 2440, 2520, 2598, 2675, 2751, 2824, 2896,
                         2967, 3035, 3102, 3166, 3229, 3290, 3349, 3406, 3461, 3513, 3564,
                         3612, 3659, 3703, 3745, 3784, 3822, 3857, 3889, 3920, 3948, 3973,
                         3996, 4017, 4036, 4052, 4065, 4076, 4085, 4091, 4095, 4096};
static inline int sine(int i) {
    int k = i & 63;
    int y = qs[(i & 64) ? 64 - k : k];
    return (i & 128) ? -y : y;
}
static const U edges[25] = {2,  4,  6,  8,  10, 12, 14, 16, 18, 20, 23,  26, 29,
                            32, 36, 40, 45, 50, 56, 63, 71, 80, 92, 106, 128};
static void frame(const I *p, U *f) {
    int x[256], y[256];
    for (int j = 0, b = 0; j < 256; j++) {
        int v = (int)p[2 * j] + p[2 * j + 1];
        x[b] = (v * (4096 - sine(j + 64))) >> 14;
        y[b] = 0;
        int m = 128;
        while (m && (b & m)) {
            b ^= m;
            m >>= 1;
        }
        b |= m;
    }
    for (int h = 1; h < 256; h *= 2) {
        unsigned sh = (h >= 8);
        for (int j = 0; j < h; j++) {
            int phase = j * (128 / h), co = sine(phase + 64), si = sine(phase);
            for (int a = j; a < 256; a += 2 * h) {
                int b = a + h;
                int r = (x[b] * co + y[b] * si) >> 12, t = (y[b] * co - x[b] * si) >> 12;
                x[b] = (x[a] - r) >> sh;
                y[b] = (y[a] - t) >> sh;
                x[a] = (x[a] + r) >> sh;
                y[a] = (y[a] + t) >> sh;
            }
        }
    }
    W top = 1;
    int peak = 2;
    for (int j = 2; j < 128; j++) {
        W v = (W)(mag(x[j]) + mag(y[j]));
        x[j] = (int)v;
        if (v > top) {
            top = v;
            peak = j;
        }
    }
    unsigned shift = 0;
    while ((top >> shift) > 2047)
        shift++;
    W power[24], total = 0, weighted = 0, field = 0;
    int count = 0;
    for (int j = 0; j < 24; j++) {
        W sum = 0;
        for (int a = edges[j]; a < edges[j + 1]; a++) {
            W v = (W)x[a] >> shift;
            sum += v * v;
            weighted += a * v;
            field += v;
            if (a > 2 && a < 127 && (W)x[a] > top / 4 && x[a] > x[a - 1] && x[a] >= x[a + 1])
                count++;
        }
        total += sum;
        power[j] = sum;
    }
    int lp = log8(total + 1);
    int flat = 0;
    for (int j = 0; j < 24; j++) {
        int dif = lp - log8(1 + power[j]);
        f[j] = (U)dif;
        flat += dif;
    }
    for (int j = 0; j < 24; j++) {
        f[24 + j] = (U)clip(128 + f[(j + 3) % 24] - f[j]);
    }
    for (int k = 1; k <= 12; k++) {
        int v = 0;
        for (int j = 0; j < 24; j++)
            v += sine(64 + ((2 * j + 1) * k * 8 + 1) / 3) * f[j];
        f[47 + k] = (U)clip(128 + (v >> 14));
    }
    f[60] = (U)peak;
    f[61] = (U)clip(2 * (int)(weighted / (field + 1)));
    f[62] = (U)count;
    f[63] = (U)(flat / 24);
    f[64] = (U)clip(log8(top));
    f[65] = (U)clip(lp + 16 * shift);
    f[66] = (U)clip(lp - 2 * log8(top >> shift));
    W sum = 0;
    for (int j = 0; j < 12; j++) {
        sum += power[j * 2] + power[j * 2 + 1];
        f[67 + j] = (U)clip(128 + log8(sum + 1) - log8(total - sum + 1));
    }
    int peak2 = 2;
    for (int i = 2; i < 128; i++)
        if (mag(i - peak) > 2 && (mag(peak2 - peak) <= 2 || x[i] > x[peak2]))
            peak2 = i;
    f[79] = (U)mag(peak2 - peak);
}

/* Causal 32 ms transform. Carry 12 ms only within each 500 ms interval.
   Use the first sample for left padding at the interval boundary. */
static void band_frame(I *page, int phase, const I *x, U *f) {
    for (int i = 0; i < 192; i++)
        page[i] = phase ? page[320 + i] : x[0];
    for (int i = 0; i < 320; i++)
        page[192 + i] = x[i];
    frame(page, f);
}
static const U literal[] = {210};
static const U steps[] = {0,  64, 80, 0,  76, 79, 0,  82, 77, 4,  83, 69, 7,  81, 84, 2, 12,
                          14, 4,  77, 86, 8,  20, 36, 0,  18, 88, 4,  70, 89, 6,  87, 90};
static const U select_feature[] = {64, 65, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,
                                   10, 14, 15, 16, 18, 19, 20, 21, 22, 23, 58, 59,
                                   60, 61, 62, 63, 66, 67, 70, 73, 76, 79, 85, 91};
static void temporal(const U *f, int i, int n, U *v) {
    int a = i > 0 ? i - 1 : 0, b = i < 24 ? i + 1 : 24, c = i > 3 ? i - 4 : 0,
        d = i < 21 ? i + 4 : 24;
    for (int j = 0; j < n; j++) {
        int center = f[n * i + j];
        v[j] = (U)center;
        int l = f[n * a + j], r = f[n * b + j], p = f[n * c + j], q = f[n * d + j];
        v[n + j] = (U)((l + r + p + q + center * 4) >> 3);
        v[n * 2 + j] = (U)mag((l + r + p + q) / 4 - center);
    }
}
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
/* Keep the reduction invariant to swapping the two half-second buffers. */
static void pool_window(const U *f, int nf, U *w) {
    for (int j = 0; j < nf; j++) {
        int lo = 255, hi = 0, sum = 0;
        for (int i = 0; i < 50; i++) {
            int a = f[nf * i + j];
            sum += a;
            if (a > hi)
                hi = a;
            if (a < lo)
                lo = a;
        }
        w[j] = (U)(sum / 50);
        w[j + nf] = (U)lo;
        w[j + 2 * nf] = (U)hi;
        w[j + 3 * nf] = (U)(hi - lo);
    }
}
static const U wrules[] = {
    147, 134, 99,  64,  148, 120, 221, 234, 227, 254, 0,   250, 20,  36,  147, 137, 142, 79,  92,
    93,  223, 241, 254, 255, 14,  30,  22,  34,  144, 146, 72,  97,  145, 135, 231, 246, 244, 8,
    0,   5,   0,   31,  144, 139, 157, 26,  108, 56,  237, 255, 12,  4,   254, 18,  25,  31,  144,
    142, 109, 104, 148, 120, 236, 253, 6,   13,  252, 12,  4,   24,  35,  175, 146, 146, 108, 51,
    242, 3,   14,  24,  11,  10,  20,  26,  76,  110, 157, 8,   93,  92,  242, 1,   240, 0,   243,
    253, 14,  21,  146, 145, 146, 121, 49,  20,  237, 242, 248, 8,   0,   0,   19,  23,  148, 137,
    28,  24,  145, 118, 240, 2,   238, 242, 0,   20,  0,   237, 145, 147, 64,  12,  144, 120, 242,
    2,   239, 243, 0,   17,  0,   9,   77,  129, 54,  47,  97,  178, 251, 245, 13,  0,   17,  235,
    12,  250, 157, 12,  135, 20,  28,  20,  250, 241, 250, 1,   22,  228, 14,  3,   72,  100, 41,
    11,  118, 71,  11,  246, 246, 251, 6,   241, 16,  7,   106, 251, 37,  93,  25,  60,  0,   8,
    6,   247, 8,   22,  18,  6,   148, 144, 37,  108, 152, 4,   10,  240, 253, 243, 22,  4,   19,
    12,  131, 61,  73,  209, 22,  118, 30,  252, 6,   8,   4,   2,   233, 245, 72,  85,  86,  98,
    100, 33,  251, 243, 10,  252, 13,  2,   2,   249, 145, 149, 39,  4,   111, 58,  27,  5,   247,
    254, 0,   253, 0,   13,  109, 103, 152, 3,   145, 112, 244, 7,   0,   249, 6,   14,  252, 4,
    148, 143, 64,  14,  45,  33,  253, 8,   245, 243, 18,  10,  3,   7,   55,  44,  84,  99,  44,
    11,  5,   255, 241, 5,   20,  24,  252, 252, 147, 112, 95,  147, 151, 29,  240, 3,   250, 4,
    1,   9,   7,   251, 142, 117, 131, 60,  2,   67,  0,   247, 6,   240, 19,  9,   246, 243, 109,
    21,  2,   10,  45,  35,  4,   247, 235, 234, 242, 235, 0,   15,  58,  102, 131, 58,  13,  35,
    9,   9,   17,  247, 239, 253, 10,  255, 56,  10,  84,  151, 152, 4,   13,  8,   236, 254, 0,
    243, 21,  12,  153, 28,  51,  24,  50,  10,  5,   249, 4,   254, 3,   255, 253, 26,  145, 132,
    64,  5,   31,  168, 240, 245, 253, 20,  253, 10,  5,   13,  124, 78,  152, 5,   28,  22,  6,
    255, 247, 226, 251, 233, 250, 248, 25,  34,  11,  35,  66,  42,  0,   252, 0,   32,  14,  8,
    11,  252, 82,  76,  108, 22,  1,   105, 243, 247, 15,  14,  17,  247, 22,  254, 142, 41,  2,
    72,  51,  21,  9,   242, 0,   247, 4,   7,   255, 248, 66,  45,  116, 63,  19,  65,  254, 255,
    10,  6,   0,   19,  251, 252, 4,   32,  65,  75,  89,  77,  27,  250, 255, 23,  3,   0,   251,
    246, 24,  71,  116, 67,  74,  71,  251, 9,   0,   254, 0,   248, 1,   227, 2,   109, 42,  11,
    33,  23,  243, 10,  1,   10,  239, 250, 243, 229};
/* Symmetric across half-buffers. Local runs stay in each 500 ms interval. */
static void summary(const U *q, U *out) {
    int best[5], low = 255, high = 0, total = 0, flux = 0;
    for (int j = 0; j < 5; j++)
        best[j] = 0;
    for (int i = 0; i < 50; i++) {
        int a = q[i], n = i % 25;
        total += a;
        if (a > high)
            high = a;
        if (a < low)
            low = a;
        if (n)
            flux += mag(a - q[i - 1]);
        int run = 0, k = 0;
        for (int j = 0; j <= n && j < 16; j++) {
            run += q[i - j];
            if (j + 1 == (1 << k)) {
                if (run > best[k])
                    best[k] = run;
                k++;
            }
        }
    }
    for (int j = 0; j < 5; j++)
        out[j] = (U)(best[j] >> j);
    out[5] = (U)low;
    out[6] = (U)(total / 50);
    out[7] = (U)(high - low);
    out[8] = (U)(flux / 48);
    out[9] = (U)(high - total / 50);
    for (int j = 0; j < 6; j++) {
        int count = 0;
        for (int i = 0; i < 50; i++)
            count += q[i] > (56 + 24 * j);
        out[10 + j] = (U)count;
    }
}
static const U frules[] = {
    35,  174, 4,   79,  71,  156, 225, 240, 230, 253, 251, 0,   0,   19,  71,  172, 40,  64,  64,
    12,  229, 236, 233, 239, 253, 255, 3,   20,  71,  173, 41,  53,  71,  162, 235, 242, 240, 0,
    0,   254, 0,   12,  71,  168, 42,  48,  70,  154, 236, 245, 239, 244, 235, 254, 255, 8,   71,
    177, 41,  49,  62,  19,  243, 232, 250, 232, 248, 0,   11,  0,   71,  163, 41,  40,  49,  87,
    241, 243, 245, 239, 249, 12,  6,   241, 70,  184, 35,  153, 60,  2,   231, 245, 229, 251, 0,
    245, 251, 6,   71,  158, 63,  44,  51,  73,  243, 253, 248, 240, 244, 0,   4,   249, 34,  187,
    55,  29,  51,  27,  240, 244, 10,  249, 9,   237, 14,  4,   71,  193, 51,  88,  45,  35,  2,
    252, 242, 241, 21,  12,  231, 4,   63,  45,  49,  70,  71,  182, 247, 246, 6,   0,   254, 9,
    248, 251, 43,  53,  71,  153, 73,  4,   244, 251, 251, 254, 246, 255, 254, 8,   68,  133, 70,
    152, 105, 0,   230, 247, 233, 246, 244, 250, 250, 3,   70,  225, 68,  125, 105, 1,   240, 242,
    250, 255, 0,   232, 0,   13,  71,  149, 70,  138, 60,  3,   234, 0,   246, 248, 248, 242, 250,
    2,   75,  13,  79,  13,  71,  138, 243, 252, 244, 3,   242, 3,   240, 6,   64,  9,   73,  2,
    59,  148, 233, 238, 246, 250, 252, 241, 2,   239, 78,  17,  62,  13,  40,  52,  254, 1,   252,
    243, 0,   8,   12,  254, 68,  131, 70,  147, 2,   54,  244, 2,   247, 244, 250, 254, 6,   255,
    62,  19,  6,   41,  64,  14,  244, 253, 254, 4,   0,   244, 0,   244, 70,  146, 38,  36,  40,
    55,  246, 251, 2,   248, 7,   6,   252, 3,   59,  145, 99,  8,   14,  48,  254, 1,   14,  2,
    251, 249, 244, 239, 36,  110, 1,   98,  51,  29,  247, 238, 9,   1,   0,   0,   227, 243, 42,
    52,  14,  110, 71,  191, 254, 1,   239, 5,   2,   9,   249, 233, 49,  74,  63,  40,  70,  220,
    241, 0,   255, 9,   0,   0,   250, 245, 2,   83,  40,  68,  69,  7,   254, 2,   10,  5,   241,
    247, 8,   254, 2,   62,  48,  36,  70,  128, 246, 10,  240, 2,   50,  1,   1,   251, 3,   9,
    38,  24,  50,  89,  241, 35,  29,  27,  248, 12,  0,   251, 34,  243, 96,  0,   55,  22,  237,
    251, 241, 1,   243, 255, 7,   11,  55,  33,  64,  11,  77,  13,  236, 9,   251, 250, 249, 253,
    0,   6,   33,  3,   50,  72,  105, 2,   1,   8,   7,   5,   255, 1,   241, 254, 71,  134, 45,
    18,  10,  57,  240, 250, 239, 241, 17,  247, 1,   254, 44,  123, 55,  101, 37,  170, 254, 0,
    37,  3,   255, 23,  251, 3,   46,  112, 51,  50,  35,  163, 1,   252, 3,   255, 49,  20,  255,
    0,   71,  150, 53,  21,  35,  156, 244, 0,   251, 11,  9,   241, 7,   0,   99,  1,   18,  51,
    56,  85,  247, 6,   255, 7,   3,   250, 254, 5,   61,  157, 107, 29,  35,  155, 4,   0,   251,
    233, 239, 235, 0,   0,   66,  40,  15,  112, 2,   87,  0,   19,  0,   247, 1,   252, 13,  6,
    60,  3,   15,  84,  60,  12,  244, 0,   2,   0,   255, 1,   4,   247, 20,  13,  62,  24,  23,
    139, 13,  22,  22,  0,   2,   253, 242, 237};

void dog_reset(Dog *d) {
    d->pos = 0;
    d->block = 0;
    d->ready = 0;
}
int dog_feed(Dog *d, const int16_t pcm[320], int *raw) {
    int ix = d->pos + d->block;
    U *y = d->f + ix * 36;
    U f[92];
    band_frame(d->page, d->pos, pcm, f);
    for (int j = 0; j < 1; j++)
        f[80 + j] = literal[j];
    for (int j = 0; j < 11; j++)
        f[81 + j] = (U)op(steps[j * 3], f[steps[j * 3 + 1]], f[steps[j * 3 + 2]]);
    for (int j = 0; j < 36; j++)
        y[j] = f[select_feature[j]];
    if (++d->pos < 25)
        return -1;
    for (int j = 0; j < 25; j++) {
        U temporal_features[108];
        temporal(d->f + d->block * 36, j, 36, temporal_features);
        int level = 128 + (execute(temporal_features, frules, 40, 3) >> 3);
        d->voice[d->block + j] = (U)(level < 0 ? 0 : level > 255 ? 255 : level);
    }
    d->pos = 0;
    d->block ^= 25;
    if (!d->ready) {
        d->ready = 1;
        return -1;
    }
    U w[160];
    pool_window(d->f, 36, w);
    summary(d->voice, w + 144);
    int score = execute(w, wrules, 36, 3);
    if (w[0] <= 4 || w[109] < 2)
        score = -32768;
    if (raw)
        *raw = score;
    return score >= DOG_THRESHOLD;
}
