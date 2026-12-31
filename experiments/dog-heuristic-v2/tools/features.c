#include "../src/wave.h"
#include "../src/ops.h"
#include "../src/program.h"
enum { NRAW = 80, LAGS = 64 };
/* 1..32, then 34..64 by 2, then 68..128 by 4. */
static int lag_at(int j) { return j < 32 ? j + 1 : j < 48 ? 2 * j - 30 : 4 * j - 124; }
void extract(const I *pcm, int halves, U *out) {
    for (int f = 0; f < halves * 25; f++, out += NRAW, pcm += 320) {
        int z = 0, prev = pcm[0], peak = 0;
        unsigned e = 1;
        for (int i = 0; i < 320; i++) {
            int v = mag(pcm[i]);
            if (v > peak)
                peak = v;
            e += v;
            z += ((uint16_t)(pcm[i] ^ prev)) >> 15;
            prev = pcm[i];
        }
        for (int j = 0; j < LAGS; j++)
            out[j] = (U)lagval(pcm, lag_at(j), e);
        out[64] = (U)log8(e);
        out[65] = (U)(z >> 1);
        out[66] = (U)(out[64] - log8((unsigned)peak + 1));
        out[67] = (U)log8((unsigned)peak + 1);
        const int delays[] = {1, 3, 8}, cols[] = {64, 0, 6, 65};
        for (int k = 0; k < 12; k++) {
            int d = delays[k / 4];
            if (d > f % 25)
                d = f % 25;
            out[68 + k] = out[cols[k % 4] - NRAW * d];
        }
    }
}
/* Offline evaluator with postfix trees. The deployed implementation uses a DAG. */
void formulas(const U *x, int n, int nf, const int16_t *code, int count, U *out) {
    for (int i = 0; i < n; i++, x += nf) {
        const int16_t *r = code;
        for (int j = 0; j < count; j++) {
            int stack[64], p = 0;
            while (*r >= 0) {
                int b = *r++;
                if (b < 512)
                    stack[p++] = b < 256 ? x[b] : b - 256;
                else {
                    p--;
                    stack[p - 1] = op(b - 512, stack[p - 1], stack[p]);
                }
            }
            r++;
            *out++ = (U)stack[0];
        }
    }
}
void predict(const U *x, int width, const U *rules, int nr, int d, int rows, int *out) {
    for (int i = 0; i < rows; i++)
        out[i] = execute(x + i * width, rules, nr, d);
}
#include "../src/reduce.h"
#include "../src/level.h"
void pool_all(const U *f, int nf, const int32_t *r, int n, U *out) {
    for (int i = 0; i < n; i++)
        pool_window(f + 25 * nf * (r[i] - 1), nf, out + 4 * nf * i);
}
void summarize_all(const U *x, const int32_t *r, int n, U *out) {
    for (int i = 0; i < n; i++)
        summary(x + 25 * (r[i] - 1), out + 16 * i);
}

#include "../src/spectral.h"
#include "../src/neighbours.h"
void spectrum(const I *x, int h, U *dest) {
    I page[512];
    for (int t = 0; t < h * 25; t++)
        band_frame(page, t % 25, x + t * 320, dest + 80 * t);
}
void neighbours(const U *f, int n, int width, U *dest) {
    for (int t = 0; t < n; t++)
        temporal(f + (t / 25) * width * 25, t % 25, width, dest + t * width * 3);
}
