#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

// Streaming Hann + 512-point FFT. Power and log-mel normalization match prepare.py.
class Frontend {
    float re[512],im[512],window[400],edge[34],cosine[256],sine[256];
    float mel[49][32];
    int16_t pcm[400];
    int fill=0,write=0,ready=0;
    void frame() {
        for(int i=0;i<512;++i) {
            re[i]=i<400?pcm[i]*(1.0f/32768)*window[i]:0;
            im[i]=0;
        }
        for(int i=1,j=0;i<512;++i) {
            int b=256;
            for(;j&b;b>>=1)j^=b;
            j^=b;
            if(i<j)std::swap(re[i],re[j]);
        }
        for(int n=2;n<=512;n*=2) {
            for(int base=0;base<512;base+=n)for(int k=0;k<n/2;++k) {
                int i=base+k,j=i+n/2,t=k*512/n;
                float x=cosine[t]*re[j]+sine[t]*im[j];
                float y=cosine[t]*im[j]-sine[t]*re[j];
                re[j]=re[i]-x; im[j]=im[i]-y;
                re[i]+=x;im[i]+=y;
            }
        }
        for(int i=0;i<=256;++i)re[i]=re[i]*re[i]+im[i]*im[i];
        for(int b=0;b<32;++b) {
            float sum=0,lo=edge[b],mid=edge[b+1],hi=edge[b+2];
            float l=1.f/(mid-lo),r=1.f/(hi-mid);
            for(int k=int(lo)+1;k<hi;++k)sum+=re[k]*std::min((k-lo)*l,(hi-k)*r);
            mel[write][b]=10.f*log10f(std::max(sum,1.e-10f));
        }
        write=(write+1)%49;
        if(ready<49)++ready;
    }
public:
    void init() {
        constexpr double pi=3.141592653589793;
        for(int k=0;k<400;++k)window[k]=.5-.5*cos(2*pi*k/399);
        for(int k=0;k<256;++k) {
            cosine[k]=cos(2*pi*k/512);sine[k]=sin(2*pi*k/512);
        }
        for(int k=0;k<34;++k)
            edge[k]=float(700*(exp(log(1+80./700)+(log(1+7600./700)-log(1+80./700))*k/33)-1)*512/16000);
        reset();
    }
    void reset(){fill=write=ready=0;}
    bool push(int16_t x) {
        pcm[fill++]=x;
        if(fill<400)return false;
        frame();
        memmove(pcm,pcm+320,80*sizeof(*pcm));fill=80;
        return ready==49;
    }
    void input(int8_t* dst,float scale,int zero) const {
        float peak=-100.f;
        for(const auto &row:mel)for(float v:row)peak=std::max(peak,v);
        for(int j=0;j<49;++j)for(float db:mel[(write+j)%49]) {
            float v=std::max(-1.f,1.f+(db-peak)/35.f);
            int q=int(lrintf(v/scale))+zero;
            *dst++=int8_t(std::max(-128,std::min(q,127)));
        }
    }
};
