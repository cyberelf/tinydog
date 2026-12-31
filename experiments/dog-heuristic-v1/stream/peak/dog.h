/* Pass consecutive 20 ms blocks of signed mono PCM at 16 kHz.
   Declare a separate Dog for each recording. Returns -1 until a window is ready.
   Returns 0 or 1 after 50 blocks, then every 25 blocks. The optional score is not a probability. */
#ifndef DOG_H
#define DOG_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define DOG_THRESHOLD (3773)
#define DOG_HOME_THRESHOLD (4979)
typedef struct {
    int16_t last,peak;
    uint8_t count;
} Dog;
void dog_reset(Dog *state);
int dog_feed(Dog *state, const int16_t pcm[320], int *score);
#ifdef __cplusplus
}
#endif
#endif
