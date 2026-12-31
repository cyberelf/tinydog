/* One frame contains 320 PCM samples at 16 kHz. No floating point. */
#include <stdint.h>
typedef uint8_t U;
typedef int16_t I;
static inline int mag(int v){return v<0?-v:v;}
static inline int log8(unsigned v){
    unsigned a=v|1u;
    int k=31-__builtin_clz(a);
    return 8*k+(int)((a<<(31-k))>>28)-8;
}
static inline int lagval(const I *x,int lag,unsigned energy){
    unsigned delta=0;
    for(int i=lag;i<320;i++)delta+=mag((int)x[i]-x[i-lag]);
    return (int)(delta*120u/energy);
}
