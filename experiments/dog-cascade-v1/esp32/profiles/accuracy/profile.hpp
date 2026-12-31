#pragma once
#include <stdint.h>
constexpr const char *kModelName = "accuracy";
constexpr int kArena = 32 * 1024;
constexpr float kScale = 0.0638194531202f;
constexpr int kZero = -19;
constexpr float kThreshold = -0.9477189183f;
constexpr bool kIntegerCut = false;
constexpr int kCutQ = 0;
constexpr int kRawAlpha = 96, kRawCut = -16672;
constexpr int kMelAlpha = 256, kMelCut = -36000;
