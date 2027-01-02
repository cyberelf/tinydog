#pragma once
#include <cstdint>

// One V5 score per 0.5 s. Reset on a new recording, dropped audio or profile change.
// Leave raw scores, original audio and timestamps available to the downstream model.
namespace tinydog {
struct Evidence {
    bool candidate;   // Original V5 positive, can begin provisional buffering.
    bool present;     // Evidence in the trailing period (may include older hits).
    bool confirmed;   // New supporting hit now. Never replay a stale high score.
    bool notify;      // First confirmation after three quiet steps (1.5 seconds).
};

class Consensus {
    uint16_t hits = 0, peaks = 0;
    uint8_t quiet = 3;
public:
    void reset() { hits = peaks = 0; quiet = 3; }

    // Use slots=5 for 3 s or 9 for 5 s. Set high=+infinity for count only.
    // For threshold-only control set need to slots+1. high >= low.
    Evidence update(float score, float low, float high, int slots = 5,
                    int need = 3, bool spaced = false) {
        if ((slots != 5 && slots != 9) || need < 1 || need > slots + 1 ||
            !(high >= low) || !(score == score)) {
            reset();
            return {};
        }
        const int mask = (1 << slots) - 1;
        const bool hit = score >= low, peak = score >= high;
        hits = ((hits << 1) | int(hit)) & mask;
        peaks = ((peaks << 1) | int(peak)) & mask;
        int count = 0;
        for (unsigned bits = hits; bits; bits &= bits - 1) ++count;
        const int first = hits & -int(hits);
        const bool spread = !spaced || int(hits) >= 4 * first;
        const bool enough = count >= need && spread;
        const bool confirmed = peak || (hit && enough);
        const bool notify = confirmed && quiet == 3;
        if (confirmed) quiet = 0;
        else if (quiet < 3) ++quiet;
        return {hit, enough || peaks != 0, confirmed, notify};
    }
};
}  // namespace tinydog
