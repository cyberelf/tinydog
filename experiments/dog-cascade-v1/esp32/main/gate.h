#pragma once
#include <stdint.h>
#include "cuts.h"
#ifndef DOG_RAW
#define DOG_RAW 0
#endif
#ifdef __cplusplus
extern "C" {
#endif
/* gate_reset is required before the first call, between recordings and on lost audio. */
typedef struct {
    int last;
#if DOG_RAW
    uint8_t frames[50][24];
    uint8_t used;
#endif
} Gate;
void gate_reset(Gate *s);
#if DOG_RAW
/* Non-overlapping 320-sample frames of signed mono PCM at 16 kHz.
   Returns 0 when waiting. A return of 1 means a score was written. */
int gate_push(Gate *s, const int16_t frame[320], int *score);
#else
/* One chronological 49 by 64 INT8 level spectrogram. Hop 500 ms. */
int gate_score(Gate *s, const int8_t spectrum[3136]);
#endif
#ifdef __cplusplus
}
#endif
