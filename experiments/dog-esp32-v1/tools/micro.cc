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
#ifdef TINYDOG_CACHE_BYTES
    MelStream<48> front;
#else
    HalfStream front;
#endif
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
        fill_input(front, it.input(0)->data.int8);
        if (it.Invoke() != kTfLiteOk)
            return 3;
        memcpy(it.input(1)->data.int8, it.output(1)->data.int8, it.input(1)->bytes);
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
    if (it.inputs_size() != 2 || it.outputs_size() != 2)
        return 2;
    const auto state_bytes = it.input(1)->bytes;
    const auto in_bytes = it.input(0)->bytes;
    const auto out_bytes = it.output(0)->bytes;
    const bool classic = in_bytes == 3072 && out_bytes == 384 &&
                         (state_bytes == 12288 || state_bytes == 6144 || state_bytes == 3072 ||
                          state_bytes == 192);
    const bool contrast = in_bytes == 6144 && state_bytes * 2 == out_bytes &&
                          out_bytes > 0 && out_bytes % 6 == 0;
    if ((!classic && !contrast) || it.output(1)->bytes != state_bytes)
        return 2;
#ifdef TINYDOG_PCM
    if (in_bytes != kInputBytes || out_bytes != 6 * kChannels)
        return 2;
#endif
    std::fprintf(stderr, "arena %zu bytes, inputs %zu %zu, outputs %zu %zu\n",
                 it.arena_used_bytes(), it.input(0)->bytes, state_bytes, it.output(0)->bytes,
                 it.output(1)->bytes);
    memset(it.input(1)->data.int8, it.input(1)->params.zero_point, it.input(1)->bytes);
#ifdef TINYDOG_PCM
    return pcm(it);
#else
    while (fread(it.input(0)->data.int8, 1, in_bytes, stdin) == in_bytes) {
        if (it.Invoke() != kTfLiteOk)
            return 3;
        memcpy(it.input(1)->data.int8, it.output(1)->data.int8, it.input(1)->bytes);
        if (fwrite(it.output(0)->data.int8, 1, out_bytes, stdout) != out_bytes)
            return 4;
    }
#endif
}
