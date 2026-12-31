"""用 Python 3 标准库从原始抽样记录、盲听预测和匿名音频重算答对数量。"""
import json,hashlib,csv,collections,wave,re
from pathlib import Path
root=Path(__file__).resolve().parent
def sha(f):
 return hashlib.sha256((root/f).read_bytes()).hexdigest()
def read(name):
 with (root/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
 with (root/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
br={'shiba inu':'柴犬','husky':'哈士奇','chihuahua':'吉娃娃','german shepherd':'德国牧羊犬','pitbull':'比特犬'}
def calc():
 spec=json.loads((root/'lock.json').read_text())
 for key,f in [('predictions','predictions.csv'),('codes','codes.csv'),('selection','sample.json')]:
  assert spec[key]==sha(f)
 plan=json.loads((root/'sample.json').read_text())
 labels=spec['keys']
 pred=read('predictions.csv')
 codes=read('codes.csv')
 assert len(pred)==len(codes)==len(plan)==300
 out=[];dogs=collections.defaultdict(list);pcms=set()
 for i,(row,code) in enumerate(zip(pred,codes),1):
  alias=row['盲号']
  assert alias==code['id']==f'D{i:03}'
  c=code['code'].lower()
  assert row['第一候选']==labels[c[0]] and row['第二候选']==labels[c[1]]
  assert row['限定柴犬或哈士奇']==labels[next(x for x in c if x in 'hs')]
  assert row['主观把握']==('较高' if code['code'][0].isupper() else '较低')
  target=plan[alias][0]
  gold=br[target['breed']]
  dog=target['dog']
  path='audio/'+alias+'.wav'
  assert row['匿名音频SHA256']==sha(path)
  with wave.open(str(root/path)) as w:
   assert w.getframerate()==16000 and w.getnchannels()==1 and w.getsampwidth()==2
   assert w.getnframes()/w.getframerate()==float(row['秒数'])
   pcm=hashlib.sha256(w.readframes(w.getnframes())).hexdigest()
   assert pcm not in pcms
   pcms.add(pcm)
  out.append(dict(**row,标注犬种=gold,犬只ID=dog,首选命中=int(gold==row['第一候选']),前二命中=int(gold in (row['第一候选'],row['第二候选'])),二选一命中=int(gold==row['限定柴犬或哈士奇']) if gold in ('柴犬','哈士奇') else '',原始路径=target['path']))
  dogs[dog].append(out[-1])
 assert len(dogs)==100
 assert all(sum(x['标注犬种']==b for x in out)==60 for b in br.values())
 by_dog=[]
 for name,s in sorted(dogs.items()):
  assert len(s)==3 and len({x['标注犬种'] for x in s})==1
  votes=collections.Counter(x['第一候选'] for x in s)
  backup=collections.Counter(x['第二候选'] for x in s)
  best=max(votes,key=lambda x:(votes[x],backup[x]))
  actual=s[0]['标注犬种']
  by_dog.append(dict(犬只ID=name,标注犬种=actual,盲号=' '.join(x['盲号'] for x in s),三次首选=' '.join(x['第一候选'] for x in s),最高票数=max(votes.values()),合并判断=best,合并命中=int(actual==best)))
 return out,by_dog
if __name__=='__main__':
 out,dogs=calc()
 for name,rows in [('results.csv',out),('dogs.csv',dogs)]:
  if (root/name).exists():assert read(name)==[{k:str(v) for k,v in r.items()} for r in rows]
 for r,field in [(out,'首选命中'),(out,'前二命中'),(out,'二选一命中'),(dogs,'合并命中')]:
  valid=[s[field] for s in r if s[field]!='']
  print(field,sum(valid),len(valid),f'{sum(valid)/len(valid):.1%}')
 for b in br.values():
  print(b,sum(x['首选命中'] for x in out if x['标注犬种']==b),'/ 60')
if __name__=='__main__':
 import array,statistics,math
 def samples(k):
  with wave.open(str(root/'audio'/(k+'.wav'))) as f:
   a=array.array('h',f.readframes(f.getnframes()))
  return a
 a,b=samples('D058'),samples('D246')
 b=b[:len(a)]
 x0,y0=statistics.mean(a),statistics.mean(b)
 cor=sum((x-x0)*(y-y0) for x,y in zip(a,b))/math.sqrt(sum((x-x0)**2 for x in a)*sum((y-y0)**2 for y in b))
 assert cor>.998
 print('D058 和 D246 开头 5.632 秒的相关系数',round(cor,6))
 trimmed=[x for x in out if x['盲号'] not in ('D058','D246')]
 print('同时移除两段',sum(x['首选命中'] for x in trimmed),len(trimmed))
