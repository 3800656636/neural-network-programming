from paired import *
from swap_grade import projection
import csv,itertools
def data(k):
 if k in ('verification','program'):
  q=read(R/'swaps.json')[k]
  y=np.asarray(read(R/'confirm_cup.json')['labels']if k=='verification'else[a['first_held']for a in read(R/'loop_pairs.json')],bool)
  return np.array(q['base']),.5,-1,y,np.ones_like(y)
 key='blind_review'if k=='first'else'wrist_blind'
 labels=list(csv.DictReader((P/(key+'.tsv')).open(encoding='utf-8-sig'),delimiter='\t'))
 y=np.array([x['held']=='1'for x in labels]);seen=np.array([x['held']!='?'for x in labels])
 src=read(R/'prospective_hand.json')if k=='first'else read(R/'wrist_test_output.json')['legacy']
 r=read(M/'cbind_wrist.json')['gate'];base=np.array(src['scores']['local_gate'])*r['sign']*r['scale']+r['center']
 assert r['at']==[99]
 return base,r['center'],r['sign'],y,seen
def run():
 out={};contents=read(R/'comparator.json')
 for k,row in contents.items():
  base,center,sign,y,seen=data(k);n=len(base)
  assert np.max(abs(base-row['baseline']))<.0001
  pair=np.arange(n)//2;twin=np.arange(n)^1
  pred=(base-center)*sign>0
  good=seen&seen[twin]
  discordant=(y!=y[twin])&good
  eligible=discordant&(pred==y)
  def score(v):
   state=(v-center)*sign>0
   record=dict(correct=int(sum((state==y)&seen)),flips=int(sum(seen&(pred!=state))),
     auc=auc(y[seen],sign*v[seen]),from_held=int(sum((state!=pred)&eligible&y)),from_empty=int(sum((state!=pred)&eligible&~y)),
     to_twin=int(sum(discordant&(state==y[twin]))),same_change=int(sum(good&~discordant&(state!=pred))),
     both_correct_flips=int(sum(((state!=pred)&eligible).reshape(-1,2).all(1))))
   if k=='program':
    g=[x['path']['never'if s else'always']['success']for x,s in zip(read(R/'loop_pairs.json'),state)]
    record.update(task=sum(g))
   return record
  phi={}
  for field,col in [('logit',0),('prob',1)]:
   D=np.array([row['factor'][str(a)]for a in range(8)])[:,:,col]
   S=np.zeros((3,len(y)))
   for path in itertools.permutations(range(3)):
    mask=0
    for adr in path:
     nxt=mask|(1<<adr)
     S[adr]+=(D[nxt]-D[mask])/6.
     mask=nxt
   assert np.max(abs(S.sum(0)-D[7]+D[0]))<1.e-6
   z=(np.where(y,-1.,1.)*sign*S)[:,discordant]
   phi[field]={}
   for name,item in zip(['context','memory','proposal','sum'],[*z,z.sum(0)]):
    phi[field][name]=dict(mean=float(item.mean()),ci=ci(item,pair[discordant]))
  t=dict(n=n,known=int(seen.sum()),discordant=int(discordant.sum()/2),eligible_held=int(sum(eligible&y)),eligible_empty=int(sum(eligible&~y)),
    check=np.asarray(row['agree']).max(0).tolist(),contributions=phi,factor={},recurrent={})
  for key,r in row['factor'].items():t['factor'][key]=score(np.asarray(r)[:,1])
  for key,r in row['recurrent'].items():
   v=np.asarray(r['gate']);result=score(v)
   result['visual']=float(np.mean(r['visual']))
   if r['path']:
    for name in ['local','path']:result[name]=projection(r[name],discordant[::2])
   t['recurrent'][key]=result
  out[k]=t
  print(k,t['eligible_held'],t['eligible_empty'],[round(h['mean'],3)for h in phi['prob'].values()])
  for name,group in [('factor',t['factor']),('recurrence',t['recurrent'])]:
   print(name,[(s,d['from_held'],d['from_empty'],d['both_correct_flips'],d.get('task'))for s,d in group.items()if not s.endswith(('rotate','remote'))])
 save(R/'comparator_summary.json',out)
if __name__=='__main__':run()
