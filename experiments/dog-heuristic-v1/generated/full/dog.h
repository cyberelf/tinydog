/* Pass consecutive 500 ms blocks of signed mono PCM at 16 kHz.
   Declare a separate Dog for each recording. First call returns -1 (warm-up).
   Subsequent calls return 0 or 1. The optional score is not a probability. */
#ifndef DOG_H
#define DOG_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define DOG_THRESHOLD (-98)
typedef struct {
    uint8_t f[4000];
    uint8_t score[50];
    uint8_t ready;
} Dog;
void dog_reset(Dog *state);
int dog_push(Dog *state, const int16_t pcm[8000], int *score);
#ifdef __cplusplus
}
#endif
#endif
