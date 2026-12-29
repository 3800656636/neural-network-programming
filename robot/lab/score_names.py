"""Post-lock scoring only. This code never writes to the compiler or training directory."""
from align import *
import hashlib
def audit(key):
 path=M/f'align_{key}.json';d=read(path)
 out=dict(lock=hashlib.sha256(path.read_bytes()).hexdigest())
 keys=[a.split(',')for a in (R/'scorer_only.csv').read_text().splitlines()]
 for split in ['fit','dev','audit']:
  y=[];yh=[];grip=[];both=[];contact=[];state=[]
  for s,j,t,i in keys:
   if s!=split:continue
   j=int(j);i=int(i)
   pred=d['proposals'][d[split]['ids'][j]]
   name={'bowl':'移放','close':'推合'}[t]
   y.append(name);yh.append(pred)
   act=np.load(f'lab/source/blind/{s}{j}.npz')['a'][2:,:,-1].mean(1)>0
   z=np.load('runs/truth_'+t+'.npz')
   ii=z['index'][:,0]==i
   b=z['both_fingers'][ii];c=z['ee_bowl_contact'][ii]
   g=np.array(d[split]['mode'][j])>0
   assert len(g)==len(b)==len(act)
   both.extend(b);state.extend(g);contact.extend(c);grip.extend(act)
  report=dict(correct=int((np.array(y)==np.array(yh)).sum()),count=len(y))
  for k,q in [('command',grip),('contact',contact),('both',both)]:
   q=np.array(q);g=np.array(state)
   report[k]=dict(n=len(q),balanced=.5*(g[q].mean()+1-g[~q].mean()),precision=q[g].mean(),recall=g[q].mean())
  out[split]=report
 print(key,out['audit'])
 return out
if __name__=='__main__':dump(R/'names.json',{k:audit(k)for k in 'AB'})

