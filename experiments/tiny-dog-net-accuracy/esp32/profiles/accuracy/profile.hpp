#pragma once
extern const unsigned char slot0[] asm("_binary_slot0_tflite_start");
extern const unsigned char slot1[] asm("_binary_slot1_tflite_start");
extern const unsigned char slot2[] asm("_binary_slot2_tflite_start");
extern const unsigned char slot3[] asm("_binary_slot3_tflite_start");
static const Network nets[]={
    {slot0,Mode::level,false,1.000000000f,5,{-40,-62,-66,-67,-51}},
    {slot1,Mode::mel,true,0.333333333f,5,{54,29,-22,-51,-8}},
    {slot2,Mode::edge,true,0.333333333f,5,{11,4,-4,7,14}},
    {slot3,Mode::mel,true,0.333333333f,5,{33,-16,-26,-16,18}}
};
constexpr float kThreshold=-0.9477189183f;
constexpr float kAlpha=0.6500000000f;
constexpr int kConsecutive=4;
constexpr float kAlert=-0.9939880073f;
constexpr float kDelayed=-0.8499953151f;
constexpr unsigned kArena=32*1024;
