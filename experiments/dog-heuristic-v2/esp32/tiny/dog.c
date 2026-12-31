#include "dog.h"
/* One frame contains 320 PCM samples at 16 kHz. No floating point. */
#include <stdint.h>
typedef uint8_t U;
typedef int16_t I;
static inline int mag(int v) { return v < 0 ? -v : v; }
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

/* mul8(D7,absdiff(min(D26,D34),D44)) */
void dog_reset(Dog *d) {
    d->count = 0;
    d->last = -1;
}
int dog_feed(Dog *d, const int16_t pcm[320], int *raw) {
    unsigned energy = 1;
    for (int i = 0; i < 320; i++)
        energy += mag(pcm[i]);
    int d6 = lagval(pcm, 7, energy);
    int d25 = lagval(pcm, 26, energy);
    int d32 = lagval(pcm, 34, energy);
    int e3 = op(2, d25, d32);
    int d37 = lagval(pcm, 44, energy);
    int e5 = op(1, e3, d37);
    int e6 = op(5, d6, e5);
    if (!d->count || e6 > d->hi)
        d->hi = (U)e6;
    if (++d->count < 25)
        return -1;
    d->count = 0;
    int last = d->last;
    d->last = d->hi;
    if (last < 0)
        return -1;
    int score = last > d->hi ? last : d->hi;
    if (raw)
        *raw = score;
    return score >= DOG_THRESHOLD;
}
