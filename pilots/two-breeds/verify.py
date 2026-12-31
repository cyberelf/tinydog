"""Run with Python 3 to verify pre-reveal predictions and reproduce breed accuracy offline."""
from pathlib import Path
import csv, hashlib, io, json, collections, wave
base=Path(__file__).resolve().parent
def sha(path):
    return hashlib.sha256((base/path).read_bytes()).hexdigest()
def read(name):
    return json.loads((base/name).read_text(encoding='utf-8'))
def tab(name):
    with (base/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def score():
    for name,expected in read('lock.json')['files'].items():
        assert sha(name)==expected,name
    fresh=read('T.json')
    old=read('R.json')
    last=read('previous-map.json')
    assert len(fresh)==len(old)==len(last)==200
    ids=tab('predictions.csv')
    assert len(ids)==len({r['盲号'] for r in ids})==400
    seen={}
    rows=[]
    for r in ids:
        k=r['盲号']
        name=Path('audio')/(k+'.wav')
        digest=sha(name)
        assert digest==r['SHA256']
        with wave.open(str(base/name)) as w:
            assert w.getnframes()/w.getframerate()==float(r['时长秒'])
        prev='' if k.startswith('T') else Path(old[k]).stem
        rel=last[prev] if prev else fresh[k]
        group,breed,name=rel.split('/')
        assert group==('validation' if prev else 'test')
        assert name.startswith(breed+'_')
        actual={'husky':'哈士奇','shiba':'柴犬'}[breed]
        pred=r['预测犬种']
        assert pred in ['哈士奇','柴犬']
        rows.append(dict(**r,实际犬种=actual,命中=str(int(actual==pred)),重复于=seen.get(digest,''),原文件路径=rel,上次盲号=prev))
        seen.setdefault(digest,k)
    return rows
def show(rows,title):
    n=len(rows)
    correct=sum(int(x['命中']) for x in rows)
    print(f'{title} {correct}/{n} = {correct/n:.2%}')
if __name__=='__main__':
    r=score()
    for g in ('新录音','复听'):
        sub=[x for x in r if x['组别']==g]
        assert len(sub)==200
        show(sub,g)
        show([x for x in sub if not x['重复于']],'  去重')
        for field in ['实际犬种','主观把握','听感线索']:
            for tag in sorted(set(x[field] for x in sub)):
                s=[x for x in sub if x[field]==tag]
                if field=='实际犬种': assert len(s)==100
                show(s,'  '+field+' '+tag)
    if (base/'results.csv').exists():
        assert tab('results.csv')==r
        print('逐条核对通过')
