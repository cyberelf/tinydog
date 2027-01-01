#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#ifdef TINYDOG_PCM
#include "frontend.hpp"
#include "head.hpp"
using namespace tinydog;
static int pcm(tflite::MicroInterpreter &it) {
    HalfStream front;
    front.init();
    TimeHead context;
    int16_t block[8000];
    int half = 0;
    puts("start_s,end_s,score,dog,home,voice");
    while (fread(block, sizeof(int16_t), 8000, stdin) == 8000) {
        for (int i = 0; i < 8000; ++i) {
            if (front.push(block[i]) != (i == 7999))
                return 5;
        }
        auto *dst = it.input(0)->data.int8;
        for (int i = 0; i < 48; ++i)
            for (int j = 0; j < 64; ++j)
                *dst++ = kMel[int(front.ring[(front.start + 48 + i) % 96][j]) + 128];
        if (it.Invoke() != kTfLiteOk)
            return 3;
        memcpy(it.input(1)->data.int8, it.output(1)->data.int8, 12288);
        if (++half == 1)
            continue;
        const float z = context.score(it.output(0)->data.int8);
        printf("%.1f,%.1f,%.9g,%d,%d,%d\n", .5 * half - 1, .5 * half, z, z >= kUnified, z >= kHome,
               z >= kVoice);
    }
    return ferror(stdin) || ferror(stdout) ? 4 : 0;
}
#endif
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(f)),
                                     std::istreambuf_iterator<char>());
    if (bytes.size() < 20000)
        return 2;
    int a = atoi(argv[2]), b = atoi(argv[3]);
    std::vector<unsigned char> persistent(a), temp(b);
    auto *alloc = tflite::MicroAllocator::Create(persistent.data(), a, temp.data(), b);
    tflite::MicroMutableOpResolver<4> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddConcatenation();
    resolver.AddAveragePool2D();
    tflite::MicroInterpreter it(tflite::GetModel(bytes.data()), resolver, alloc);
    if (it.AllocateTensors() != kTfLiteOk)
        return 1;
    std::fprintf(stderr, "arena %zu bytes, inputs %zu %zu, outputs %zu %zu\n",
                 it.arena_used_bytes(), it.input(0)->bytes, it.input(1)->bytes, it.output(0)->bytes,
                 it.output(1)->bytes);
    if (it.inputs_size() != 2 || it.outputs_size() != 2 || it.input(0)->bytes != 3072 ||
        it.input(1)->bytes != 12288 || it.output(0)->bytes != 384 || it.output(1)->bytes != 12288)
        return 2;
    memset(it.input(1)->data.int8, it.input(1)->params.zero_point, 12288);
#ifdef TINYDOG_PCM
    return pcm(it);
#else
    while (fread(it.input(0)->data.int8, 1, 3072, stdin) == 3072) {
        if (it.Invoke() != kTfLiteOk)
            return 3;
        memcpy(it.input(1)->data.int8, it.output(1)->data.int8, 12288);
        if (fwrite(it.output(0)->data.int8, 1, 384, stdout) != 384)
            return 4;
    }
#endif
}
