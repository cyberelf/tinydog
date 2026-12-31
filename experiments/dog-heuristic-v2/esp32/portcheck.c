/* Optional port check. Run once outside the audio callback. No audio recordings required. */
#include "dog.h"
/* Golden scores for the four released detectors. No code in the detector depends on this file. */
#if DOG_THRESHOLD == 45
static const int exact[6] = {0, 6, 128, 128, 100, 6};
#elif DOG_THRESHOLD == -64
static const int exact[6] = {-32768, -124, 50, 87, 15, -124};
#elif DOG_THRESHOLD == -76
static const int exact[6] = {-32768, -139, -176, -235, -101, -83};
#elif DOG_THRESHOLD == -106
static const int exact[6] = {-32768, -332, -84, -140, -68, -322};
#else
#error Use the released source and original threshold.
#endif
static Dog state;
static int16_t samples[320];
int dog_portcheck(void) {
    dog_reset(&state);
    uint32_t seed = 103;
    for (int f = 0; f < 175; ++f) {
        for (int j = 0; j < 320; ++j) {
            seed = seed * 1664525u + 1013904223u;
            int n = (int)(seed >> 20) - 2048;
            int p = 12 + (f % 29);
            int tone = 700 * ((j + p) % (2 * p) - p);
            samples[j] =
                (f < 50 || f >= 150)
                    ? 0
                    : (f < 75 ? n : (f < 100 ? tone : (f < 125 ? tone + n : (j < 250 ? n : 0))));
        }
        int score = 1234567;
        int bit = dog_feed(&state, samples, &score);
        if (f < 49 || (f + 1) % 25 != 0) {
            if (bit != -1 || score != 1234567)
                return f + 1;
        } else {
            int expected = exact[(f - 49) / 25];
            if (score != expected || bit != (expected >= DOG_THRESHOLD))
                return f + 1;
        }
    }
    return 0;
}

#ifdef DOG_TEST_MAIN
int main(void) { return dog_portcheck(); }
#endif
