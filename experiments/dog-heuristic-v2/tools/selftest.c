/* Compile with or without sanitizers. Exercise both the frame and block APIs. */
#include "dog.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef FEED
#define NS 320
#define PUSH dog_feed
#else
#define NS 8000
#define PUSH dog_push
#endif
static int16_t pcm[8000];
static uint32_t m = 1;
static int16_t sample(int j, int kind) {
    m = m * 1664525u + 1013904223u;
    switch (kind) {
    case 0:
        return 0;
    case 1:
        return INT16_MIN;
    case 2:
        return INT16_MAX;
    case 3:
        return (j & 1) ? INT16_MIN : INT16_MAX;
    case 4:
        return j == 123 ? INT16_MAX : 0;
    case 5:
        return (j & 1) ? 1 : -1;
    case 6:
        return ((j / 24) % 2) ? INT16_MAX : INT16_MIN;
    default:
        return (int16_t)(m >> 16);
    }
}
int main(void) {
    Dog d, b;
    memset(&d, 0xCC, sizeof d);
    memset(&b, 0xA5, sizeof b);
    for (int kind = 0; kind < 40; kind++) {
        dog_reset(&d);
        dog_reset(&b);
        for (int i = 0; i < 8; i++) {
            for (int j = 0; j < 8000; j++)
                pcm[j] = sample(j, kind);
            for (int j = 0; j < 8000; j += NS) {
                int raw = -987654321;
                int bit = PUSH(&d, pcm + j, &raw);
                assert(bit == PUSH(&b, pcm + j, NULL));
                if (i == 0 || j + NS < 8000) {
                    assert(bit == -1 && raw == -987654321);
                } else {
                    assert(bit == (raw >= DOG_THRESHOLD));
                    if (kind < 4)
                        assert(bit == 0);
                }
            }
        }
    }
    printf("passed, state %zu B\n", sizeof(Dog));
    return 0;
}
