"""Build an offline comparison with all figures read from the sealed run."""

import json

from audio4 import R, loadjson


def build():
    data = loadjson(R / "metrics.json")
    second = loadjson(R / "second_metrics.json")
    compact = {}
    for k in ["fresh", "excluding_known_overlap", "test"]:
        a = data[k]
        compact[k] = {n: a[n] for n in ("files", "positive", "windows")}
        compact[k]["models"] = {
            m: {n: x[n] for n in ("precision", "recall", "f1", "fp", "fn", "tp")}
            for m, x in a["models"].items()
            if m != "v4fusion"
        }
        compact[k]["interval"] = a["intervals"][data["primary"]]["vs_v5"]["f1"]
        compact[k]["best"] = a["models"][data["primary"]]["ranking"]["best_min"]
    compact["control"] = {
        k: second["control"][k] for k in ("files", "positive", "windows")
    }
    compact["control"]["models"] = {}
    for k, entry in compact.items():
        follow = second[k]
        for m in ("original", "tuned", "temporal"):
            entry["models"]["expanded" if m == "original" else m] = {
                name: follow["models"][m][name]
                for name in ("precision", "recall", "f1", "fp", "fn", "tp")
            }
        if k != "control":
            entry["interval"] = follow["intervals"]["temporal"]["vs_v5"]["f1"]
    html = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>犬声检测复测</title>
<style>
:root{color-scheme:light dark;--dim:var(--muted-foreground,light-dark(#56636d,#a5b0bf));--line:var(--border,light-dark(#dae1e6,#435463));--em:light-dark(#087262,#60d8b7);--prev:light-dark(#66819b,#95aec6);--target:light-dark(#ae5b0e,#ffb55d)}
body{margin:0;font-family:var(--font-sans,system-ui,sans-serif);font-size:14px;line-height:1.55;color:var(--foreground,light-dark(#192635,#edf1f7));font-variant-numeric:tabular-nums}
*{box-sizing:border-box}nav{display:flex;gap:5px;flex-wrap:wrap;margin:2px 0 10px}button{background:transparent;color:inherit;cursor:pointer;padding:6px 11px;border:1px solid var(--line);border-radius:var(--radius,8px);font:inherit;font-weight:550}button[aria-pressed=true]{background:color-mix(in srgb,var(--em) 12%,transparent);border-color:var(--em);color:var(--em)}
.meta,.note,.head{font-size:12px;color:var(--dim)}.meta{display:flex;align-items:center;justify-content:space-between;gap:4px;flex-wrap:wrap}.mark{color:var(--target);white-space:nowrap}
.row{display:grid;grid-template-columns:1.08fr repeat(3,1fr);align-items:center;gap:18px;padding:10px 0;border-bottom:1px solid var(--line)}.row.head{padding:11px 0 5px}.row.head span:not(:first-child){text-align:right}.title{font-weight:550}.bar{display:block;height:6px;border-radius:3px;background:color-mix(in srgb,var(--prev) 17%,transparent);position:relative;margin:4px 0 1px}.bar i{display:block;height:100%;border-radius:3px;background:var(--prev)}.bar b{position:absolute;left:95%;top:-2px;height:10px;width:1.5px;background:var(--target)}.row strong{display:block;text-align:right;font-size:15px;font-weight:570}.main .bar i{background:var(--em)}.main{color:var(--em)}.main strong,.main .title{font-weight:730}
.detail{margin-top:12px;font-size:14px}.note{margin-top:5px}.note em{font-style:normal;font-weight:600}.delta{font-weight:680}.bar:focus-visible,button:focus-visible{outline:2px solid var(--em);outline-offset:2px}
@media(max-width:480px){body{font-size:13px}button{font-size:11px;padding:5px}.row{gap:8px;grid-template-columns:1.2fr repeat(3,1fr);padding:9px 0}.row strong{font-size:13px}.detail{font-size:13px}.meta,.note{font-size:12px}.row .title{font-size:12px}nav{gap:4px}}
</style></head><body>
<nav aria-label="评测数据"><button data-k="fresh">家庭 997</button><button data-k="excluding_known_overlap">去重 940</button><button data-k="test">犬声 345</button><button data-k="control">合成 768</button></nav>
<main aria-live="polite"></main>
<script>
const data=DATASET,primary="temporal",fmt=x=>(x*100).toFixed(2),num=x=>x.toLocaleString('en-US');
function change(x){return (x>0?'+':'')+fmt(x)}
function row(key,label,v){return '<div class="row '+(key===primary?'main':'')+'"><span class="title">'+label+'</span>'+['precision','recall','f1'].map((m,j)=>'<div><strong>'+fmt(v[m])+'%</strong><span class="bar"><i style="width:'+fmt(v[m])+'%"></i>'+(j<2?'<b></b>':'')+'</span></div>').join('')+'</div>'}
function show(key){
document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.k===key)));
const d=data[key],v=d.models[primary],old=d.models.v5||d.models.expanded;
let text='<div class="meta"><span>'+num(d.windows)+' 个 1 秒窗口 · '+num(d.positive)+' 个含犬声</span><span class="mark">│ 95% 目标</span></div>';
text+='<div class="row head"><span>模型</span><span>精确率</span><span>召回率</span><span>F1</span></div>';
for(const [k,n] of [['v4','V4 独立'],['v5','V5'],['general','V6 通用'],['expanded','V6 融合'],['tuned','只调阈值'],['temporal','相邻补检']])if(d.models[k])text+=row(k,n,d.models[k]);
text+='<div class="detail">相邻补检命中 <b>'+num(v.tp)+'</b> 个窗口，误报 <b>'+v.fp+'</b> 个，漏检 <b>'+v.fn+'</b> 个。相对 '+(key==='control'?'V6 融合':'V5')+'，F1 <span class="delta">'+change(v.f1-old.f1)+'</span> 个百分点。</div>';
if(key==='control')text+='<div class="note">合成音频只作对照，未纳入真实家庭录音成绩。</div>';
else text+='<div class="note">F1 变化的 95% 配对区间为 '+change(d.interval[0])+' 至 '+change(d.interval[1])+' 个百分点。'+({fresh:'其中 57 段与外部训练清单重合。',excluding_known_overlap:'已排除外部清单中同视频、同时间的 57 段。',test:'按来源频道分组重采样。'}[key])+'</div>';
text+='<div class="note">查看首轮结果后追加了降阈值和相邻补检两组实验。阈值只用开发数据选择。</div>';
document.querySelector('main').innerHTML=text;
}document.querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>show(b.dataset.k)));show('fresh');
</script></body></html>"""
    (R / "comparison.html").write_text(html.replace("DATASET", json.dumps(compact)))


if __name__ == "__main__":
    build()
