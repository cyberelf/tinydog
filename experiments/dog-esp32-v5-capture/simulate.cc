// Desktop verification of the very same recorder that the ESP32 firmware uses.
#include "capture.hpp"
#include <vector>
#include <cstring>
using namespace tinydog;
static bool collect(void *ctx, const uint8_t *p, unsigned n) {
    auto &v = *static_cast<std::vector<uint8_t> *>(ctx);
    v.insert(v.end(), p, p + n);
    return true;
}
extern "C" int simulate(const int16_t *x, int n, const float *scores, int count,
                        float high, uint8_t *buf, int capacity, int gap_at) {
    std::vector<uint8_t> wire;
    std::vector<uint32_t> pages(kPages * kPageWords);
    Recorder r(collect, &wire, high);
    for (int i = 0; i < kPages; ++i) r.page(i, pages.data() + i * kPageWords);
    int k = 0;
    bool ready = false;
    if (!r.gap()) return -1;
    for (int i = 0; i < n; ++i) {
        if (i == gap_at) {
            if (!r.gap()) return -1;
            ready = false;
        }
        if (r.push(x[i])) {
            Evidence e{};
            if (ready && k >= count) return -2;
            if (!r.advance(ready, ready ? scores[k++] : 0, e)) return -3;
            ready = true;
        }
    }
    if (k != count || !r.finish() || int(wire.size()) > capacity) return -4;
    std::memcpy(buf, wire.data(), wire.size());
    return int(wire.size());
}
