/* Pass consecutive 20 ms blocks of signed mono PCM at 16 kHz.
   Declare a separate Dog for each recording. Returns -1 until a window is ready.
   Returns 0 or 1 after 50 blocks, then every 25 blocks. The optional score is not a probability. */
#ifndef DOG_H
#define DOG_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define DOG_THRESHOLD (-58)
#define DOG_HOME_THRESHOLD (132)
typedef struct {
    uint16_t sum[32];
    uint8_t lo[32],hi[32],pos,block,ready;
} Dog;
void dog_reset(Dog *state);
int dog_feed(Dog *state, const int16_t pcm[320], int *score);
#ifdef __cplusplus
}
#endif
#endif
