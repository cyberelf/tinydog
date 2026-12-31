"""Create optional onboard parity vectors with generated PCM, no corpus audio."""

import numpy as np
from extract import compute
from freeze import gate
from network import infer
from support import MODES, rules_dir


def make():
    n = 325
    r = 123
    a = np.zeros(n * 320, dtype="i2")
    for i in range(n):
        for j in range(320):
            r = (1664525 * r + 1013904223) & 0xFFFFFFFF
            v = (r >> 16) - 32768
            period = 14 + (i % 17)
            tone = 650 * ((j + period) % (2 * period) - period)
            a[320 * i + j] = (
                0 if i < 75 or 175 <= i < 250 else v if i < 125 else tone + (v >> 3)
            )
    t = n // 25 - 1
    idx = {"right": np.arange(1, t + 1, dtype="i"), "offsets": np.arange(t) * 8000}
    np.savez("gold_index.npz", **idx)
    raw, mel, q = compute(a.reshape(-1, 8000), idx)
    for key, x in zip(["raw", "mel", "int8"], [raw, mel, q]):
        np.save("gold." + key + ".npy", x)

    def line(v):
        return "{" + ", ".join(map(str, v)) + "}"

    pcm = gate("gold", "raw")
    spec = gate("gold", "mel")
    h = """#pragma once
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
"""
    h += "constexpr int reference_pcm[] = " + line(pcm) + ";\n"
    h += "constexpr int reference_mel[] = " + line(spec) + ";\n"
    (rules_dir() / "golden.hpp").write_text(h)
    print("PCM", pcm, "MEL", spec, flush=True)
    for mode in MODES:
        _z, qraw, *_ = infer(mode, q)
        f = rules_dir().parent / "profiles" / mode / "expected.hpp"
        f.write_text(
            "#pragma once\n#include <stdint.h>\nconstexpr int8_t reference_logits[][5] = {\n"
            + ",\n".join(map(line, qraw))
            + "\n};\n"
        )


if __name__ == "__main__":
    make()
