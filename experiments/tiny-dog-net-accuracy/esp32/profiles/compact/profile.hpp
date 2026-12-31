#pragma once
extern const unsigned char slot0[] asm("_binary_slot0_tflite_start");
extern const unsigned char slot1[] asm("_binary_slot1_tflite_start");
static const Network nets[]={
    {slot0,Mode::level,false,1.000000000f,5,{-24,-17,-19,-26,-23}},
    {slot1,Mode::mel,true,1.000000000f,5,{33,-16,-26,-16,18}}
};
constexpr float kThreshold=-0.8942916989f;
constexpr float kAlpha=0.5000000000f;
constexpr int kConsecutive=4;
constexpr float kAlert=-0.8929489553f;
constexpr float kDelayed=-0.4162619114f;
constexpr unsigned kArena=20*1024;
