#pragma once
#include <stdint.h>
constexpr int kTestFrames = 325;
inline void generate_test_frame(int i,int16_t *x,uint32_t &rnd){
    for(int j=0;j<320;j++){
        rnd=1664525u*rnd+1013904223u;
        int v=int(rnd>>16)-32768;
        int period=14+i%17;
        int tone=650*((j+period)%(2*period)-period);
        x[j]=(i<75 || (i>=175 && i<250))?0:i<125?v:tone+(v>>3);
    }
}
constexpr int reference_pcm[] = {-258, -258, -130, -226, -120, -48, -94, -190, -258, -61, -41, -41};
constexpr int reference_mel[] = {-640, -640, -344, -238, -226, -322, -344, -440, -640, -323, -301, -331};
