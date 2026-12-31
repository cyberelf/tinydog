/* Pass consecutive 20 ms blocks of signed mono PCM at 16 kHz.
   Declare a separate Dog for each recording. Returns -1 while waiting.
   First decision after 50 blocks, then one per 25 blocks. The optional score is not a probability.
 */
#ifndef DOG_H
#define DOG_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define DOG_THRESHOLD (-76)
#define DOG_HOME_THRESHOLD (183)
typedef struct {
    int16_t page[512];
    uint8_t f[1800];
    uint8_t voice[50];
    uint8_t pos, block, ready;
} Dog;
void dog_reset(Dog *state);
int dog_feed(Dog *state, const int16_t pcm[320], int *score);
#ifdef __cplusplus
}
#endif
#endif
