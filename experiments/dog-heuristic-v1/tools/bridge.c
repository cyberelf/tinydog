#if NANO
#include "../src/nano.h"
#else
#include "../src/features.h"
#endif
#include "../src/program.h"
void extract(const I *audio, U *out, int n){
    for(int i=0;i<n;i++)half_frames(audio+8000*i,out+i*FR*NF);
}
void windows(const U *f,const int32_t *r,U *out,int n){
    for(int i=0;i<n;i++)aggregate(f+(r[i]-1)*FR*NF,out+i*NW);
}
void augment(const U *f,U *out,int n){
#if SPECTRAL
    for(int i=0;i<n;i++)temporal(f+i/FR*FR*NF,i%FR,out+i*NE);
#else
    for(int i=0;i<n*NF;i++)out[i]=f[i];
#endif
}
void reduce_scores(const U *v,const int32_t *r,U *out,int n){
#if SPECTRAL
    for(int i=0;i<n;i++)summary(v+(r[i]-1)*FR,out+i*NW+BASIC);
#endif
}
void predict(const U *x,int width,const U *rules,int nr,int d,int rows,int *out){
    for(int i=0;i<rows;i++)out[i]=execute(x+i*width,rules,nr,d);
}
