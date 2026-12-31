/* Divide absolute differences by local energy. At full scale d*120 fits uint32_t. */
#include <stdint.h>
typedef uint8_t U;
typedef int16_t I;
enum { FR=25,NF=8,NW=32 };
static void half_frames(const I *x,U *v){
    for(int n=0;n<25;n++,x+=320){
        unsigned energy=1;
        for(int j=0;j<320;j++)energy+=__builtin_abs((int)x[j]);
        for(int k=1;k<=128;k*=2){
            unsigned d=0;
            for(int j=k;j<320;j++)d+=__builtin_abs((int)x[j]-x[j-k]);
            *v++=(U)(d*120u/energy);
        }
    }
}
static void aggregate(const U *v,U *w){
    for(int j=0;j<8;j++){
        int lo=255,hi=0,sum=0;
        for(int i=0;i<50;i++){
            int q=v[i*8+j];sum+=q;
            if(q<lo)lo=q;
            if(q>hi)hi=q;
        }
        w[j]=(U)(sum/50);w[j+8]=(U)lo;w[j+16]=(U)hi;w[j+24]=(U)(hi-lo);
    }
}
