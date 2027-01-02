#pragma once
#include "consensus.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace tinydog {
// Only for the locked ESP32 V5 home profile. These are scores, not probabilities.
constexpr float kLow = -0.8051445484161377f;
constexpr float kBalanced = -0.27694374322891235f;
constexpr float kKeep = -0.48463839292526245f;
constexpr int kHop = 8000;
constexpr int kBlocks = 6;
constexpr int kPageWords = 1000;
constexpr int kPages = kHop * kBlocks / 2 / kPageWords;
using Writer = bool (*)(void *, const uint8_t *, unsigned);
constexpr uint32_t
    Start = 1, End = 2, Gap = 4, Scored = 8, Candidate = 16,
    Present = 32, Confirmed = 64, Notify = 128;

class Recorder {
    // Aligned 32-bit accesses allow pages in ESP32 instruction RAM.
    volatile uint32_t *pages[kPages] = {};
    struct Info {
        uint32_t samples, flags;
        float score;
        bool keep;
    } meta[kBlocks] = {};
    Consensus gate;
    uint32_t done = 0, next = 0, until = 0, epoch = 0;
    unsigned fill = 0;
    uint32_t low_sample = 0;
    bool streaming = false;
    float high;
    Writer sink;
    void *user;

    volatile uint32_t &word(uint32_t block, unsigned pair) {
        const unsigned index = (block % kBlocks) * (kHop / 2) + pair;
        return pages[index / kPageWords][index % kPageWords];
    }
    static uint32_t crc(uint32_t c, const uint8_t *buf, unsigned size) {
        while (size--) {
            c ^= *buf++;
            for (int b = 0; b < 8; ++b)
                c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
        }
        return c;
    }
    bool packet(uint32_t index, uint32_t flags, uint32_t samples, float score) {
        // Little endian header, PCM16LE payload, CRC32 over header and payload.
        static_assert(sizeof(float) == 4);
        uint32_t header[] = {0x35474454, 0x314d4350, epoch, index, samples, flags, 0};
        std::memcpy(&header[6], &score, 4);
        const auto *raw = reinterpret_cast<const uint8_t *>(header);
        uint32_t c = crc(~0u, raw, sizeof header);
        if (!sink(user, raw, sizeof header)) return false;
        uint32_t scratch[125];
        for (unsigned offset = 0; offset < samples; offset += 250) {
            const unsigned n = std::min<uint32_t>(250, samples - offset);
            for (unsigned j = 0; j < (n + 1) / 2; ++j)
                scratch[j] = word(index, offset / 2 + j);
            raw = reinterpret_cast<const uint8_t *>(scratch);
            c = crc(c, raw, n * 2);
            if (!sink(user, raw, n * 2)) return false;
        }
        c = ~c;
        return sink(user, reinterpret_cast<const uint8_t *>(&c), sizeof c);
    }
    bool release() {
        const auto &b = meta[next % kBlocks];
        if (b.keep) {
            if (!packet(next, b.flags | (streaming ? 0u : Start), b.samples, b.score))
                return false;
        } else if (streaming && !packet(next, End, 0, 0)) {
            return false;
        }
        streaming = b.keep;
        ++next;
        return true;
    }

public:
    Recorder(Writer write, void *ctx, float threshold = kKeep)
        : high(threshold), sink(write), user(ctx) {}
    void page(unsigned i, uint32_t *p) { pages[i] = p; }
    // Mark discontinuities explicitly. Never bridge holes in the input signal.
    bool gap() {
        done = next = until = fill = 0;
        streaming = false;
        gate.reset();
        ++epoch;
        return packet(0, Gap, 0, 0);
    }
    bool push(int16_t sample) {
        if ((fill & 1u) == 0) low_sample = uint16_t(sample);
        else word(done, fill / 2) = low_sample | (uint32_t(uint16_t(sample)) << 16);
        return ++fill == kHop;
    }
    // Called once for each full hop. The first half second only primes the model.
    bool advance(bool scored, float score, Evidence &out) {
        if (!fill || fill > kHop || (scored && !std::isfinite(score))) return false;
        if (fill & 1u) word(done, fill / 2) = low_sample;
        out = scored ? gate.update(score, kLow, high) : Evidence{};
        uint32_t bits = (scored ? Scored : 0u) | (out.candidate ? Candidate : 0u)
            | (out.present ? Present : 0u) | (out.confirmed ? Confirmed : 0u)
            | (out.notify ? Notify : 0u);
        auto &b = meta[done % kBlocks];
        b = {fill, bits, scored ? score : 0.f, done < until};
        ++done;
        fill = 0;
        if (out.confirmed) {
            for (uint32_t i = next; i < done; ++i) meta[i % kBlocks].keep = true;
        }
        if (out.confirmed || (out.candidate && done <= until)) until = done + 3;
        // At this point no future confirmation can change the oldest half second.
        return done - next < kBlocks || release();
    }
    // Offline end of input. Preserve a partial last hop, without inventing a score.
    bool finish() {
        Evidence out{};
        if (fill && !advance(false, 0, out)) return false;
        while (next < done) if (!release()) return false;
        if (streaming && !packet(done, End, 0, 0)) return false;
        streaming = false;
        return true;
    }
};
}  // namespace tinydog
