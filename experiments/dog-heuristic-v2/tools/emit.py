"""Lower compact arithmetic programs to actual standalone C99 without float or malloc."""

from pathlib import Path

from compile_gp import SRC, api
from discover import LAGS, fmt


def array(name, values):
    assert values and min(values) >= 0 and max(values) < 256
    return (
        "static const U "
        + name
        + "[]={\n"
        + ",\n".join(
            "    " + ",".join(map(str, values[j : j + 16]))
            for j in range(0, len(values), 16)
        )
        + "\n};\n"
    )


def code_rules(name, rows):
    return array(name, [i for row in rows for i in row])


def wave():
    return (SRC / "wave.h").read_text()


def direct(tree):
    lines = []
    known = {}
    stack = []
    for k in tree:
        if k < 256:
            assert k < 64
            if k not in known:
                lines.append(f"    int d{k}=lagval(pcm,{LAGS[k]},energy);")
                known[k] = "d" + str(k)
            stack.append(known[k])
        elif k < 512:
            stack.append(str(k - 256))
        else:
            b = stack.pop()
            a = stack.pop()
            v = "e" + str(len(lines))
            lines.append(f"    int {v}=op({k - 512},{a},{b});")
            stack.append(v)
    assert len(stack) == 1
    return "\n".join(lines), stack[0]


def emit_one(cfg):
    body = wave() + (SRC / "ops.h").read_text()
    lines, root = direct(cfg["tree"])
    body += f"""
/* {fmt(cfg["tree"])} */
void dog_reset(Dog *d){{d->count=0;}}
int dog_feed(Dog *d,const int16_t pcm[320],int *raw){{
    unsigned energy=1;
    for(int i=0;i<320;i++)energy+=mag(pcm[i]);
{lines}
    if(!d->count || {root}>d->hi)d->hi=(U){root};
    if(++d->count<25)return -1;
    d->count=0;
    int last=d->last;
    d->last=d->hi;
    if(last<0)return -1;
    int score=last>d->hi?last:d->hi;
    if(raw)*raw=score;
    return score>=DOG_THRESHOLD;
}}
"""
    return (
        body.replace("d->count=0;}", "d->count=0;d->last=-1;}"),
        "    int16_t last;\n    uint8_t hi,count;",
        4,
    )


def dag(exprs):
    # Lower common subtrees exactly once. Reuse common lag measurements.
    seen = {}
    ops = []
    leaves = set()
    consts = set()
    outputs = []
    for t in exprs:
        s = []
        for k in t:
            if k < 512:
                (leaves if k < 256 else consts).add(k)
                s.append(k)
            else:
                b = s.pop()
                a = s.pop()
                item = (k - 512, a, b)
                if item not in seen:
                    seen[item] = 512 + len(ops)
                    ops.append(item)
                s.append(seen[item])
        assert len(s) == 1
        outputs.append(s[0])
    return ops, leaves, sorted(consts), outputs


def genbank(cfg, inline=False):
    ops, leaves, consts, roots = dag(cfg["expr"])
    leaves.update(cfg["direct"])
    spec = cfg.get("spec", False)
    contextual = not spec and any(68 <= x < 80 for x in leaves)
    if contextual:
        leaves.update([0, 6, 64, 65])
    lags = sorted(k for k in leaves if k < 64)
    assert cfg["direct"][:2] == ([64, 65] if spec else [0, 64])
    pre = list(range(80)) if spec else lags + sorted(k for k in leaves if k >= 64)
    index = {k: j for j, k in enumerate([*pre, *consts])}
    for j in range(len(ops)):
        index[512 + j] = len(pre) + len(consts) + j
    assert len(index) < 256 or inline
    out = cfg["direct"] + roots
    assert len(out) <= 60
    text = wave()
    if ops:
        text += (SRC / "ops.h").read_text()
    if spec:
        text += (SRC / "spectral.h").read_text()
    else:
        text += array("lags", [LAGS[x] for x in lags])
    if not inline:
        if consts:
            text += array("literal", [x - 256 for x in consts])
        if ops:
            text += array(
                "steps", [item for k, a, b in ops for item in (k, index[a], index[b])]
            )
        text += array("select_feature", [index[i] for i in out])
    if contextual:
        delays = [v - 68 for v in pre if 68 <= v < 80]
        cols = [index[z] for z in [64, 0, 6, 65]]
        text += array("remember", cols)
        text += array("past", [x for v in delays for x in [(1, 3, 8)[v // 4], v % 4]])
    n = len(out)
    if spec:
        body = [
            "    U f[" + str(len(index)) + "];",
            "    band_frame(d->page,d->pos,pcm,f);",
        ]
    else:
        body = ["    U f[" + str(len(index)) + "];", "    unsigned energy=1;"]
        zero = 65 in index
        crest = 66 in index or 67 in index
        if zero:
            body.append("    int z=0,previous=pcm[0];")
        if crest:
            body.append("    int peak=0;")
        body += ["    for(int i=0;i<320;i++){", "        int a=mag(pcm[i]);energy+=a;"]
        if zero:
            body.append("        z+=((uint16_t)(pcm[i]^previous))>>15;previous=pcm[i];")
        if crest:
            body.append("        if(a>peak)peak=a;")
        body += [
            "    }",
            f"    for(int i=0;i<{len(lags)};i++)f[i]=(U)lagval(pcm,lags[i],energy);",
            f"    f[{index[64]}]=(U)log8(energy);",
        ]
        for key, value in [
            (65, "z>>1"),
            (66, "log8(energy)-log8((unsigned)peak+1)"),
            (67, "log8((unsigned)peak+1)"),
        ]:
            if key in index:
                body.append(f"    f[{index[key]}]=(U)({value});")
        if contextual:
            off = len(pre) - len(delays)
            body += [
                f"""    for(int j=0;j<4;j++)d->trace[d->pos*4+j]=f[remember[j]];
        for(int j=0;j<{len(delays)};j++){{
            int at=(int)d->pos-past[2*j];
            f[{off}+j]=d->trace[4*(at>0?at:0)+past[2*j+1]];
        }}"""
            ]
    if inline:
        for k in consts:
            body.append(f"    f[{index[k]}]={k - 256};")
        for j, (k, a, b) in enumerate(ops):
            body.append(
                f"    f[{index[j + 512]}]=(U)op({k},f[{index[a]}],f[{index[b]}]);"
            )
        for j, i in enumerate(out):
            body.append(f"    y[{j}]=f[{index[i]}];")
    else:
        if consts:
            body.append(
                f"    for(int j=0;j<{len(consts)};j++)f[{len(pre)}+j]=literal[j];"
            )
        if ops:
            body.append(
                f"    for(int j=0;j<{len(ops)};j++)f[{len(pre) + len(consts)}+j]=(U)op(steps[j*3],f[steps[j*3+1]],f[steps[j*3+2]]);"
            )
        body.append(f"    for(int j=0;j<{n};j++)y[j]=f[select_feature[j]];")
    return text, "\n".join(body), n, contextual


def emit_rules(cfg, inline):
    body, extract, n, timed = genbank(cfg, inline)
    frame = cfg.get("frame", [])
    expand = cfg.get("expand", False) and bool(frame)
    if expand:
        body += (SRC / "neighbours.h").read_text()
    body += (
        (SRC / "program.h").read_text()
        + (SRC / "reduce.h").read_text()
        + code_rules("wrules", cfg["window"])
    )
    if frame:
        body += (SRC / "level.h").read_text() + code_rules("frules", frame)
    fields = f"    uint8_t f[{50 * n}];\n"
    if timed:
        fields += "    uint8_t trace[100];\n"
    if frame:
        fields += "    uint8_t voice[50];\n"
    fields += "    uint8_t pos,block,ready;"
    state = n * 50 + 100 * timed + 50 * bool(frame) + 3
    if cfg.get("spec"):
        fields = "    int16_t page[512];\n" + fields
        state = (state + 1025) // 2 * 2
    body += f"""
void dog_reset(Dog *d){{d->pos=0;d->block=0;d->ready=0;}}
int dog_feed(Dog *d,const int16_t pcm[320],int *raw){{
    int ix=d->pos+d->block;
    U *y=d->f+ix*{n};
{extract}
"""
    if frame and not expand:
        body += f"""    int level=128+(execute(y,frules,{len(frame)},{cfg["fd"]})>>3);
    d->voice[ix]=(U)(level<0?0:level>255?255:level);
"""
    body += "    if(++d->pos<25)return -1;\n"
    if expand:
        body += f"""    for(int j=0;j<25;j++){{
        U temporal_features[{n * 3}];
        temporal(d->f+d->block*{n},j,{n},temporal_features);
        int level=128+(execute(temporal_features,frules,{len(frame)},{cfg["fd"]})>>3);
        d->voice[d->block+j]=(U)(level<0?0:level>255?255:level);
    }}
"""
    body += f"""    d->pos=0;
    d->block^=25;
    if(!d->ready){{d->ready=1;return -1;}}
    U w[{4 * n + 16 * bool(frame)}];
    pool_window(d->f,{n},w);
"""
    if frame:
        body += f"    summary(d->voice,w+{4 * n});\n"
    body += f"""    int score=execute(w,wrules,{len(cfg["window"])},{cfg["wd"]});
    if(w[0]<=4 || w[{3 * n + 1}]<2)score=-32768;
    if(raw)*raw=score;
    return score>=DOG_THRESHOLD;
}}
"""
    return body, fields, state


def render(dest, cfg, t, home, inline=False):
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    if cfg["type"] == "formula":
        body, fields, state = emit_one(cfg)
    elif cfg.get("moments"):
        body, fields, state = moments(cfg, inline)
    else:
        body, fields, state = emit_rules(cfg, inline)
    header = api(t, fields).replace(
        "typedef struct {", f"#define DOG_HOME_THRESHOLD ({home})\ntypedef struct {{"
    )
    (dest / "dog.c").write_text('#include "dog.h"\n' + body)
    (dest / "dog.h").write_text(header)
    return state


def moments(cfg, inline):
    body, extract, n, timed = genbank(cfg, inline)
    assert not cfg["frame"] and not timed and not cfg.get("spec")
    body += (SRC / "program.h").read_text() + code_rules("wrules", cfg["window"])
    fields = f"    uint16_t sum[{2 * n}];\n    uint8_t lo[{2 * n}],hi[{2 * n}],pos,block,ready;"
    body += f"""
enum {{ N={n},WC={len(cfg["window"])},WD={cfg["wd"]} }};
void dog_reset(Dog *d){{d->pos=0;d->block=0;d->ready=0;}}
int dog_feed(Dog *d,const int16_t pcm[320],int *raw){{
    U y[N];
{extract}
"""
    return body + (SRC / "moments.h").read_text(), fields, 8 * n + 4
