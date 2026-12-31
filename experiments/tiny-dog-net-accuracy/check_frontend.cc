#include "esp32/main/frontend.hpp"
#include <cstdio>
#include <cstdlib>
int main(int argc, char **argv) {
    if (argc != 4)
        return 1;
    Frontend f;
    f.init();
    int16_t pcm[16000];
    int8_t features[49 * 64];
    while (fread(pcm, sizeof *pcm, 16000, stdin) == 16000) {
        f.reset();
        bool valid = false;
        for (auto x : pcm)
            valid |= f.push(x);
        if (!valid)
            return 2;
        f.input(features, std::atof(argv[1]), std::atoi(argv[2]), Mode(std::atoi(argv[3])));
        fwrite(features, 1, sizeof features, stdout);
    }
}
