"""Compile a read-only visual condition from a frozen body/visual world model. No labels."""
from u_net import *
from holding import bit,selector,separate
from cross_hold import scoreall,real_model
def predict(m,z,write=None):
 v,s,t=m(z,write)
 return v[:,-1],s[:,-1],t
def batch_pred(m,z):
 return tuple(torch.cat(x)for x in zip(*(predict(m,q)for q in z.split(12))))
def main_rule(m,state,z,actual):
 h=state[:,-1]
 impact=[]
 for j in range(16):
  x=h.clone();x[:,j]=h[:,j].mean()
  u=m.sensor(x)[:,2]
  impact.append(float(((u-actual).square()-(z-actual).square()).mean()))
 idx=int(np.argmax(impact))
 row=h[:,idx];cen=row.mean()
 for _ in range(35):
  hi=row>cen
  assert hi.any()and (~hi).any()
  high,low=row[hi].mean(),row[~hi].mean()
  cen=(high+low)*.5
 qr=dict(at=[idx],center=float(cen),sign=1 if m.sensor.weight[2,idx]>0 else -1,scale=float((high-low)*.5))
 return qr,impact
def auto_rule(b,b0):
 mode,sil,eig=separate(b[:,-1])
 y=torch.as_tensor(mode,device=b.device).bool()
 response=(b-b0).square().mean((1,2)).sqrt()
 if response[y].median()<response[~y].median():y=~y
 return selector(b[:,-1],y),dict(count=int(y.sum()),sil=sil,eig=eig,change=[float(response[k].median())for k in [~y,y]])
def unpack(state,rule):
 score=bit(state[:,-1],rule);j=rule['at'][0];y=score>0
 u=state[:,3,j]
 ref=torch.stack((u[~y].mean(),u[y].mean()))
 return dict(**rule,mid=float(u.mean()),donors=ref.tolist(),above=int(y.sum()))
@torch.inference_mode()
def fit():
 m=loadu();X,Y,_,idx,jo=cache('train')
 assert len(idx)==505
 x=X[idx[:,:3]].float()
 v,s,b=batch_pred(m,x);b0=batch_pred(m,X[jo].float())[2]
 real=body(Y,idx)
 q,imp=main_rule(m,b,s[:,2],real[:,2])
 a,st=auto_rule(b,b0)
 r=dict(sha=digest(m),n=len(x),rise=unpack(b,q),unsup=unpack(b,a),importance=imp,cluster=st)
 # For simulation transfer after the DROID choice. Training histories only.
 j=q['at'][0];low,high=r['rise']['donors']
 def evaluate(c):return torch.cat([bit(predict(m,g,write4(j,c))[2][:,-1],q)for g in x.split(10)])
 p0=evaluate(low);p1=evaluate(high)
 scores=torch.minimum(-p0,p1)
 ix=int(scores.argmax())
 r['reference']=dict(index=ix,negative=float(p0[ix]),positive=float(p1[ix]),responsive=int((scores>0).sum()))
 torch.save(dict(x=x[ix:ix+1].clone(),b=b[ix,3].clone(),sha=r['sha']),M/'u_reference.pt')
 save(M/'u_rule.json',r);print('addresses',r['rise'],r['unsup'],r['reference'],flush=True)
def exchange(b,rule,kind):
 j=rule['at'][0]
 code=(bit(b[:,-1],rule)>0).long();donor=b.new_tensor(rule['donors'])
 val=donor[code if kind=='same'else 1-code]
 if kind=='mean':val=val*0+rule['mid']
 addr=(j+7)%16 if kind=='remote'else j
 # Compute a delta before moving it to the wrong address.
 return write4(addr,b[:,3,addr]+(val-b[:,3,j]))
def measure(m,x,future,rules):
 v,s,b=predict(m,x)
 d={}
 def record(name,pred):
  v,s,b=pred
  d[name+'_pose']=s.tolist()
  d[name+'_mse']=(v-future).square().mean((1,2)).tolist()
  for key in ('rise','unsup'):d[name+'_'+key]=bit(b[:,-1],rules[key]).tolist()
 record('base',(v,s,b))
 for key in ('rise','unsup'):
  for kind in ['swap','same','remote','mean']:
   record(key+'_'+kind,predict(m,x,exchange(b,rules[key],kind)))
 short=x.clone();short[:,0]=short[:,1]
 record('short',predict(m,short))
 return d
@torch.inference_mode()
def holdout():
 w=loadu();r=read(M/'u_rule.json');assert r['sha']==digest(w)
 c=real_model()
 with np.load(U/'holdout.npz')as d:z=tensors(d['x'])
 assert z.shape==(200,7,144,128)
 now=z[:,[2,4,5]];pre=z[:,:3];dest=z[:,6]
 defs=[]
 for i in range(0,len(z),10):
  sub=slice(i,i+10)
  defs.append(measure(w,now[sub],dest[sub],r))
 out={k:sum([q[k]for q in defs],[])for k in defs[0]}
 b=batch_pred(w,pre)[2]
 for key in ['rise','unsup']:out['pre_'+key]=bit(b[:,-1],r[key]).tolist()
 prev=scoreall(c,z[:,3:6],'wrist','wrist',dest)
 out['c']=prev['scores']['local_gate']
 for a in ['swap','same','rotate','remote']:out['c_'+a]=prev['tests']['local_gate'][a]
 out['c_pre']=scoreall(c,z[:,:3],'wrist','wrist',causal=False)['scores']['local_gate']
 assert all(len(v)==len(z)and np.isfinite(v).all() for v in out.values())
 save(R/'u_holdout.json',out)
 print('unlabeled predictions complete',len(z),len(out),flush=True)
if __name__=='__main__':fit();holdout()
