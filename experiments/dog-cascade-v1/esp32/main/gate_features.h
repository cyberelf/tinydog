#pragma once
#include <stdint.h>
/* Shared offline and embedded integer feature extraction. No model weights or allocation. */
enum { GATE_PCM_COLS=24, GATE_MEL_COLS=32, GATE_STATS=7 };
static inline int g_abs(int v) {return v<0?-v:v;}
static inline int g_min(int a,int b){return a<b?a:b;}
static inline int g_max(int a,int b){return a>b?a:b;}
static inline int g_log(unsigned v){unsigned a=v|1u;int m=31-__builtin_clz(a);return 8*m+(int)((a<<(31-m))>>28)-8;}
static inline void g_pcm(const int16_t *x,uint8_t *row){
    /* Downsample via pair averaging. Keep a high frequency residual. */
    static const uint8_t delays[]={1,2,3,4,5,7,8,10,12,13,14,17,22,24,28,36};
    int16_t b[160]; unsigned mag=1,peak=0,zc=0,hf=0;
    for(int i=0;i<160;i++){
        int a=x[2*i],c=x[2*i+1],v=(a+c)>>1;
        b[i]=(int16_t)v;
        unsigned h=(unsigned)g_abs(v);
        mag+=h;
        if(h>peak)peak=h;
        zc+=i && ((v^b[i-1])<0);
        hf+=g_abs(a-c);
    }
    for(int k=0;k<16;k++){
        unsigned d=0;
        for(int i=delays[k];i<160;i++)d+=g_abs(b[i]-b[i-delays[k]]);
        row[k]=(uint8_t)(120u*d/mag);
    }
    row[16]=(uint8_t)g_log(mag);row[17]=(uint8_t)zc;
    row[18]=(uint8_t)(g_log(peak+1)+64-g_log(mag));
    row[19]=(uint8_t)((255u*hf)/(hf+mag));
    row[20]=(uint8_t)((row[2]*g_abs(g_min(row[9],row[11])-row[12]))>>8);
    row[21]=(uint8_t)g_abs((row[0]+g_min(row[2],121))/2-g_max(row[4],row[5]));
    row[22]=(uint8_t)((g_max(0,row[4]-row[0])+g_abs(row[10]-g_min(row[11],row[12])))/2);
    row[23]=(uint8_t)(g_max(row[4],row[5])-g_min(g_min(row[4],row[5]),row[3]));
}
static inline void g_mel(const int8_t *x,uint8_t *f){
    for(int i=0;i<49;i++,x+=64,f+=32){
        int hi=0,at=0,total=0,tonal=0,diff=0,flux=0,lo=255;
        for(int b=0;b<16;b++){
            int top=0;
            for(int j=b*4;j<b*4+4;j++){
                int v=x[j]+128;
                if(v>hi){hi=v;at=j;}
                if(v<lo)lo=v;
                total+=v;top=g_max(top,v);
                if(j)diff+=g_abs(x[j]-x[j-1]);
                if(j && j<63)tonal+=g_max(0,x[j]-g_max(x[j-1],x[j+1]));
                if(i)flux+=g_abs(x[j]-x[j-64]);
            }
            f[b]=(uint8_t)top;
        }
        for(int b=0;b<8;b++)f[16+b]=(uint8_t)(hi-g_max(f[b*2],f[b*2+1]));
        f[24]=(uint8_t)hi;f[25]=(uint8_t)at;
        f[26]=(uint8_t)(total>>6);f[27]=(uint8_t)(hi-(total>>6));
        f[28]=(uint8_t)g_min(255,tonal>>2);f[29]=(uint8_t)g_min(255,diff>>4);
        f[30]=(uint8_t)g_min(255,flux>>4);f[31]=(uint8_t)(hi-lo);
    }
}
static inline void g_pool(const uint8_t *x,int n,int w,uint8_t *out){
    /* Pool the aligned one second window, preserving short bursts and movement. */
    for(int j=0;j<w;j++){
        int lo=255,hi=0,sum=0,motion=0,q4=0,q12=0,m4=0,m12=0;
        for(int i=0;i<n;i++){
            int a=x[w*i+j];
            lo=g_min(lo,a);hi=g_max(hi,a);sum+=a;
            if(i)motion+=g_abs(a-x[w*(i-1)+j]);
            q4+=a;q12+=a;
            if(i>=4)q4-=x[w*(i-4)+j];
            if(i>=12)q12-=x[w*(i-12)+j];
            m4=g_max(m4,q4);m12=g_max(m12,q12);
        }
        out[j]=(uint8_t)(sum/n);out[w+j]=(uint8_t)lo;out[2*w+j]=(uint8_t)hi;
        out[3*w+j]=(uint8_t)(hi-lo);out[4*w+j]=(uint8_t)(motion/(n-1));
        out[5*w+j]=(uint8_t)(m4/4);out[6*w+j]=(uint8_t)(m12/12);
    }
}
static inline int g_vote(const uint8_t *x,const uint8_t *p,int n,int d){
    int result=0;
    for(int i=0;i<n;i++){
        int b=0;
        for(int j=0;j<d;j++){b=2*b+(x[p[0]]>p[1]);p+=2;}
        result+=(int8_t)p[b];p+=(1<<d);
    }
    return result;
}
