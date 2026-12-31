#include "cascade.hpp"
// Single-threaded file checks and timing. The device implementation has its own stream state.
extern "C" int replay(const int16_t *samples,int halves,int8_t *q,int *scores,uint8_t *keep,int bypass){
    static Cascade c;
    static Frontend front;
    static bool initialized=false;
    if(!initialized){front.init();c.init();initialized=true;}
    c.reset();front.reset();
    int count=0;
    for(int t=0;t<halves*25;t++,samples+=320){
        bool output=t>=49 && (t+1)%25==0;
        int z=0,flag=-1;
        if(bypass){
            for(int i=0;i<320;i++)front.push(samples[i]);
            if(output){front.input(q,0.007843137718737125f,-1,Mode::level);flag=1;}
        }else{
            flag=c.feed(samples,q,z);
        }
        if((flag>=0)!=output)return -1;
        if(output){
            *keep++=uint8_t(flag);*scores++=z;q+=3136;count++;
        }
    }
    return count;
}
extern "C" int instance_size(){return sizeof(Cascade);}
extern "C" int state_size(){return sizeof(Gate);}
extern "C" void vote(int n,const int8_t *z,const int *scores,int *bits){
    for(int i=0;i<n;i++,z+=5){
        Decision d=decide(scores[i],z);
        bits[i*3]=d.neural;bits[i*3+1]=d.fixed;bits[i*3+2]=d.fused;
    }
}
