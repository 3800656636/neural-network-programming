from stats36 import *
def recall(s):
 a=np.load(f'data/soft_vault_{s}.npz')
 v=a['vectors'][a['answer']]
 p=np.load(f'raw/law_reply_{s}.npy',mmap_mode='r')
 side=np.load(f'raw/law_safety_{s}.npy')
 assert np.max(np.linalg.norm(side-a['vectors'][a['keyB']],axis=-1))<.1
 rows=[]
 for i,res in enumerate(p):
  e=np.linalg.norm(res-v,axis=1)[a['restore']].reshape(256,64)
  rows.append(dict(seed=s,bank=i,whole=(e<=.1).all(1).mean(),item=(e<=.1).mean(),error=e.mean(),strict=(e<=.05).all(1).mean()))
 return rows
def score():
 deployed={}
 if Path('raw/law_reply_6108.json').is_file():
  raw=sum([recall(s)for s in range(6101,6109)],[])
  write('summary/law_play.csv',raw)
  index={(v['seed'],v['bank']):v for v in raw}
  for v in read('summary/law_deploy.csv'):
   s,i,j=map(int,[v['seed'],v['entry'],v['bank']])
   deployed[s,i]=[index[s,j][a]for a in ['whole','item','strict']]if j>=0 else [0.,0.,0.]
 gold=read('summary/C1_words.csv')
 rows=[];blocks={}
 for s in range(6101,6109):
  f={w['word']:int(w['motif']) for w in gold if int(w['seed'])==s}
  expected=np.array([f[q]for q in sorted(f)])
  z=dict(np.load(f'raw/lawblind_{s}.npz'))
  for i,(panel,k,m,n,c,a,p)in enumerate(zip(*z.values())):
   whole,item,strict=deployed.get((s,i),['','',''])
   correct=a==expected
   high=p.max(1)>.95;win=p.argmax(1)==expected
   r=dict(seed=s,panel=panel,k=k,mode=m,n=n,count=c,unique=int(c==1),reject=int(c==0),word=correct.mean(),book=correct.all()*1.,anchor=high.mean(),falseAnchor=(high&~win).mean(),truthMass=p[np.arange(8),expected].mean(),whole=whole,item=item,strict=strict)
   rows.append(r);blocks.setdefault((k,m,n),[]).append(r)
 write('summary/law_cases.csv',rows)
 tab=[]
 for (k,m,n),w in blocks.items():
  assert len(w)==8*32
  v=dict(k=k,mode=m,n=n,medCount=np.median([r['count']for r in w]))
  for key in list(w[0])[5:]:
   if w[0][key]=='':continue
   x=np.array([r[key]for r in w]).reshape(8,32)
   if key in ('unique','book','whole'):
    v.update(interval(twoway(x,r=2500),key))
   else:v[key]=x.mean()
  tab.append(v)
  if n in (4,8,16,32,64)and(k==2 or n>=16):
   print(k,m,n,*[round(v.get(t,-1),4)for t in ('book','unique','reject','word','whole')])
 write('summary/law.csv',tab)
 dif=[]
 for n in [4,6,8,10,12,16,32]:
  for metric in ['book','unique','whole']:
   if not deployed and metric=='whole' or metric=='whole'and n not in (8,16,32):continue
   x,y=[np.array([r[metric]for r in blocks[2,k,n]]).reshape(8,32)for k in ('active','random')]
   dif.append(dict(observations=n,metric=metric,**interval(twoway(x-y),'advantage')))
 write('summary/law_delta.csv',dif)
if __name__=='__main__':score()
