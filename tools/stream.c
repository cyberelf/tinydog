/* stdin is little-endian signed 16-bit PCM. Use one process per recording. */
#include "dog.h"
#include <stdio.h>
#include <string.h>
int main(int argc, char **argv) {
    Dog state;
    unsigned char buf[640];
    int16_t samples[320];
    int threshold = argc == 2 && strcmp(argv[1], "home") == 0
                        ? DOG_HOME_THRESHOLD : DOG_THRESHOLD;
    dog_reset(&state);
    puts("start_s,end_s,score,threshold,dog");
    for (long block = 1; fread(buf, 1, sizeof buf, stdin) == sizeof buf; ++block) {
        for (int i = 0; i < 320; ++i)
            samples[i] = (int16_t)(buf[2*i] + 256 * buf[2*i+1]);
        int score;
        if (dog_feed(&state, samples, &score) >= 0)
            printf("%.2f,%.2f,%d,%d,%d\n", block/50.0-1, block/50.0, score,
                   threshold, score >= threshold);
    }
    return ferror(stdin) || ferror(stdout);
}
