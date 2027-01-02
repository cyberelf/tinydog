#include "consensus.hpp"

// Host verification only, no command-line parsing or audio I/O.
extern "C" int check_gate(const float* scores, const int* ids, int size, float low,
                          float high, int slots, int need, int spaced, uint8_t* bits) {
    tinydog::Consensus d;
    for (int i=0; i<size; ++i) {
        if (i==0 || ids[i]!=ids[i-1]) d.reset();
        auto step = d.update(scores[i], low, high, slots, need, spaced != 0);
        bits[i] = step.candidate | step.present << 1 | step.confirmed << 2 | step.notify << 3;
    }
    return int(sizeof(d));
}
