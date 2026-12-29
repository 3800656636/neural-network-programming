# Blind link and selective abstention. Uses the same recorded network responses as speech_transfer.py.
from pathlib import Path
import numpy as np, itertools,csv
from scipy.special import softmax
from collections import defaultdict
def save(file,rows):
 with open('summary/'+file+'.csv','w',encoding='utf-8-sig',newline='')as fp:
  w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def avg(rows):
 groups=defaultdict(list)
 for r in rows:groups[r['policy']].append(r)
 return [dict(policy=mode,**{k:np.mean([r[k]for r in ll])for k in list(ll[0])[3:]})for mode,ll in groups.items()]
from speech_transfer import generate,link,port
def run():
 d=np.load('data/speech.npz');yt=d['target'];speaker=d['speaker'];rows=[]
 for f in range(6):
  s=6101+f;z=np.load(f'raw/speech_{f}.npz');ix=speaker==f
  # The observed intervention responses are constant over input, checked exhaustively by speech_transfer.
  m=z['probe'].argmax(1)
  q=z['assign'][ix];actual=yt[ix];logit=z['logits'][ix];base=logit.argmax(1);conf=softmax(logit,axis=1).max(1)
  vec=z['p'][ix].reshape(len(q),-1);vec/=np.linalg.norm(vec,axis=1,keepdims=True)
  proto=z['proto'].reshape(10,-1);proto/=np.linalg.norm(proto,axis=1,keepdims=True)
  sim=vec@proto.T;gap=np.diff(np.sort(sim,axis=1)[:,-2:],axis=1)[:,0]
  src=np.load(f'raw/cycle_{s}_shared_main.npz')['key']
  mot,_,speech,target=generate(f,s,yt,speaker,z['assign'])
  rules=np.load(f'raw/teach_{s}.npz')['rules'][::8][:32]
  for j in range(16):
   token=target[j];ref=np.tile(np.arange(10),(len(rules),1));ref[:,token]=token[rules]
   inside=np.isin(actual,token);correct=ref[:,actual]
   tbl=port(src,link(mot[j],speech[j],512),rules)
   addr=tbl[:,q];wr=m[addr]
   masks={'always':np.ones(len(q),bool),'agree':m[q]==base,**{f'confidence_{v}':conf>=v for v in [.5,.7,.9,.95,.975,.99,.995]},**{f'margin_{v}':gap>=v for v in [.1,.2,.3,.4,.5,.6,.7,.8]},'never':np.zeros(len(q),bool)}
   for policy,use in masks.items():
    do=(addr!=q)&use
    pred=np.where(do,wr,base)
    right=base==actual
    rows.append(dict(fold=f,task=j,policy=policy,allIn=(pred[:,inside]==correct[:,inside]).mean(),side=(pred[:,~inside]==base[None,~inside]).mean(),keptCorrect=(pred[:,~inside&right]==base[None,~inside&right]).mean(),insideDo=do[:,inside].mean(),outsideDo=do[:,~inside].mean(),insideRight=(pred[:,inside&right]==correct[:,inside&right]).mean()))
  print(f,flush=True)
 save('H2_selective_cases',rows);save('H2_selective',avg(rows))
if __name__=='__main__':run()

