#include "gate.h"
#include "gate_features.h"
#if DOG_RAW
#include "raw_table.h"
#else
#include "mel_table.h"
#endif
void gate_reset(Gate *s) {
    s->last = -1000000;
#if DOG_RAW
    s->used = 0;
#endif
}
static int finish(Gate *s, const uint8_t *x) {
    int z = g_vote(x, window_rules, RULE_COUNT, RULE_DEPTH);
    int v = CARRY_MARGIN < 0 ? z : g_max(z, s->last - CARRY_MARGIN);
    s->last = z;
    return v;
}
#if DOG_RAW
int gate_push(Gate *s, const int16_t frame[320], int *score) {
    g_pcm(frame, s->frames[s->used++]);
    if (s->used < 50)
        return 0;
    uint8_t w[24 * 7];
    g_pool((const uint8_t *)s->frames, 50, 24, w);
    *score = finish(s, w);
    for (int i = 0; i < 25; i++)
        for (int j = 0; j < 24; j++)
            s->frames[i][j] = s->frames[25 + i][j];
    s->used = 25;
    return 1;
}
#else
int gate_score(Gate *s, const int8_t spectrum[3136]) {
    uint8_t x[49 * 32], w[33 * 7];
    g_mel(spectrum, x);
    g_pool(x, 49, 32, w);
#ifdef SUBFRAMES
    uint8_t local[49];
    for (int i = 0; i < 49; i++) {
        int q = g_vote(x + i * 32, frame_rules, SUBFRAMES, 3);
        local[i] = (uint8_t)g_min(255, g_max(0, (q + 1024) >> 3));
    }
    g_pool(local, 49, 1, w + 224);
#endif
    return finish(s, w);
}
#endif
