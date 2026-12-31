#include "dog.h"
int state_bytes(void) { return sizeof(Dog); }
int score_file(const int16_t *pcm, int n, int *out, uint8_t *decisions) {
    Dog state;
    dog_reset(&state);
    int used = 0;
    for (int k = 1; k <= 25 * n; k++) {
        int raw = 0;
        int decision = dog_feed(&state, pcm + 320 * (k - 1), &raw);
        if (k < 50 || k % 25) {
            if (decision != -1)
                return -1;
        } else {
            if ((decision != 0 && decision != 1) || decision != (raw >= DOG_THRESHOLD))
                return -2;
            out[used] = raw;
            decisions[used++] = decision;
        }
    }
    return used;
}
