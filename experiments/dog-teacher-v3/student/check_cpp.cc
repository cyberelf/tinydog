#include "esp32/detector.hpp"
#include <cstdio>
#include <cstring>
static tiny_dog::Detector model;
int main(int argc,char** argv) {
    model.begin();
    if (argc==2 && !std::strcmp(argv[1],"features")) {
        while (fread(model.input(),1,49*64,stdin)==49*64) {
            auto z=model.infer();
            fwrite(z,1,tiny_dog::kFrames,stdout);
        }
    } else {
        int16_t x[16000];
        bool dog=false;float z=0;
        while (fread(x,2,16000,stdin)==16000) {
            if (argc==1) model.reset();
            for (auto v:x) if (model.push(v,dog,z)) fwrite(&z,sizeof z,1,stdout);
        }
    }
    std::fprintf(stderr,"detector_bytes=%zu\n",sizeof(model));
}
