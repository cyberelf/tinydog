#include "cascade.hpp"
#include "golden.hpp"
#include "expected.hpp"
#include <cassert>
#include <cstdio>
int main(){
    Cascade pipe;
    pipe.init();
    int16_t buf[320];
    int8_t input[3136];
    for(int round=0;round<2;round++){
        pipe.reset();uint32_t rnd=123;int n=0;
        for(int i=0;i<kTestFrames;i++){
            generate_test_frame(i,buf,rnd);
            int score=0;
            int result=pipe.feed(buf,input,score);
            if(i<49 || (i+1)%25){assert(result==-1);continue;}
            assert(score==(DOG_RAW?reference_pcm[n]:reference_mel[n]));
            assert(result==(score>=kPass));
            Decision d=decide(score,reference_logits[n++]);
            assert(d.fixed==0||d.fixed==1);
        }
        assert(n==12);
    }
    printf("%s raw=%d target=%d ok\n",kModelName,DOG_RAW,DOG_RECALL);
}
