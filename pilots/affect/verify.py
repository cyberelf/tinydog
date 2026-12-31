"""用 Python 3 标准库检查盲测文件和 WAV 校验值，按盲号重算得分。"""
from pathlib import Path
from collections import Counter
import csv, hashlib, json, wave

base = Path(__file__).resolve().parent
def digest(name):
    return hashlib.sha256((base / name).read_bytes()).hexdigest()
def read_csv(name):
    with (base / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def load():
    lock = json.loads((base/'lock.json').read_text())
    for name, expected in lock['files'].items():
        assert digest(name) == expected, name
    mapping = json.loads((base/'map.json').read_text())
    truth = read_csv('husky_validation_labels.csv') + read_csv('shiba_validation_labels.csv')
    labels = {row['audio_id']:row for row in truth}
    preds = read_csv('blind.csv')
    assert len(preds)==len(mapping)==len(labels)==len(truth)==lock['n']==200
    assert len({r['盲号'] for r in preds})==len({r['音频SHA256'] for r in preds})==200
    assert set(labels)=={Path(file).stem for file in mapping.values()}
    out=[]
    for r in preds:
        clip=r['盲号']
        file='audio/'+clip+'.wav'
        assert digest(file)==r['音频SHA256'], file
        with wave.open(str(base/file)) as w:
            assert float(r['时长秒']) == w.getnframes()/w.getframerate()
        key=Path(mapping[clip]).stem
        ref=labels[key]
        val,aro=ref['valence'],ref['arousal']
        assert val in ('Negative','Neutral','Positive') and aro in ('Low','Medium','High')
        out.append(dict(**r,audio_id=key,犬种='哈士奇' if key.startswith('husky_') else '柴犬',标注效价=val,标注唤醒度=aro,
            效价命中=int(val==r['预测效价']),唤醒度命中=int(aro==r['预测唤醒度']),同时命中=int(val==r['预测效价'] and aro==r['预测唤醒度'])))
    return out
def score(rows):
    for title,keys in [('情绪效价',['效价']),('激动程度',['唤醒度']),('两项全对',['效价','唤醒度'])]:
        gold=Counter(tuple(r['标注'+k] for k in keys) for r in rows)
        hits=sum(all(r['标注'+k]==r['预测'+k] for k in keys) for r in rows)
        print(f'{title}  {hits}/{len(rows)} = {hits/len(rows):.1%}  最常见 {gold.most_common(1)[0]}')
if __name__=='__main__':
    print('lock.json SHA256',digest('lock.json'))
    result=load()
    score(result)
    if (base/'results.csv').exists():
        assert read_csv('results.csv') == [{k:str(v) for k,v in r.items()} for r in result]
        print('逐条对照表校验通过')
