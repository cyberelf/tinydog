#include "head.hpp"
extern "C" void evaluate(const int *file, const int8_t *emb, int n, float *out) {
    tinydog::TimeHead head;
    for (int j = 0; j < n; j++) {
        if (!j || file[j] != file[j - 1])
            head.reset();
        out[j] = head.score(emb + j * 6 * tinydog::kChannels);
    }
}
