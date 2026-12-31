#pragma once
#include "frontend.hpp"
#include "coefficients.hpp"

// Fixed INT8 CNN for one-second windows. The caller provides signed 16 kHz mono PCM.
// Allocate one persistent Detector per stream, outside the microcontroller task stack.
namespace tiny_dog {
class Detector {
    Frontend audio;
    int8_t odd[kOdd], even[kEven];
    int hops = 0;

    static int scale(int32_t a, int32_t multiplier, int shift) {
        const int64_t product = int64_t(a) * multiplier;
        const int64_t rounding = product >= 0 ? (int64_t(1) << 30) : 1 - (int64_t(1) << 30);
        const int32_t high = int32_t((product + rounding) / (int64_t(1) << 31));
        if (shift == 0) return high;
        const int mask = int((uint32_t(1) << shift) - 1);
        const int half = (mask >> 1) + int(high < 0);
        return (high >> shift) + ((high & mask) > half);
    }
    static void forward(const Layer& l, const int8_t* src, int8_t* dst) {
        for (int y=0; y<l.oh; ++y) for (int x=0; x<l.ow; ++x) {
            for (int c=0; c<l.oc; ++c) {
                int32_t sum = l.bias[c];
                for (int j=0; j<l.kh; ++j) {
                    const int iy = y*l.stride + j - l.pad;
                    if (iy < 0 || iy >= l.ih) continue;
                    for (int k=0; k<l.kw; ++k) {
                        const int ix = x*l.stride + k - l.pad;
                        if (ix < 0 || ix >= l.iw) continue;
                        const int8_t* row = src + (iy*l.iw + ix)*l.ic;
                        const int8_t* w = l.w + ((c*l.kh+j)*l.kw+k)*l.ic;
                        for (int i=0; i<l.ic; ++i) sum += (int(row[i])-l.iz)*int(w[i]);
                    }
                }
                int value = l.oz+scale(sum,l.mult[c],l.rshift[c]);
                *dst++ = int8_t(std::max(l.low,std::min(127,value)));
            }
        }
    }
public:
    void begin() { audio.init(); hops=0; }
    void reset() { audio.reset(); hops=0; }
    int8_t* input() { return even; }
    const int8_t* infer() {
        int8_t *src=even,*dst=odd;
        for (const Layer& layer : layers) {
            forward(layer,src,dst);
            std::swap(src,dst);
        }
        return src;
    }
    static float score(const int8_t* output) {
        float biggest=-1.0e20f,total=0;
        for (int i=0;i<kFrames;++i) {
            const float v=(int(output[i])-kOutZero)*kOutScale;
            biggest=std::max(biggest,v);
            total+=v;
        }
        return .75f*biggest+.25f*(total/kFrames);
    }
    // Returns true when a score is ready. is_dog is updated once every 8000 samples.
    bool push(int16_t sample,bool& is_dog,float& value) {
        if (!audio.push(sample)) return false;
        const bool emit = (hops == 0);
        hops = (hops+1)%25;
        if (!emit) return false;
        audio.input(even,kInScale,kInZero,Mode(kMode));
        value=score(infer());
        is_dog=value>=kCut;
        return true;
    }
};
}
