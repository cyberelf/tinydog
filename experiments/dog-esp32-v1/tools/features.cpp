#include "frontend.hpp"
extern "C" int extract(const int16_t *samples, int n, int8_t *out) {
    tinydog::HalfStream detector;
    detector.init();
    int k = 0;
    bool prev = false;
    for (int i = 0; i < n; ++i) {
        if (!detector.push(samples[i]))
            continue;
        if (!prev) {
            prev = true;
            continue;
        }
        detector.read(out + k * 96 * 64);
        ++k;
    }
    return k;
}
