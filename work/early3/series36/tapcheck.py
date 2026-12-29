from taptour import *
from recurrence_final import trace
class Neutral(Machine):
 def __init__(self,m,n,s):
  super().__init__(m,n,s)
 def forward(self,st,k=None,replay=None):
  q=self.q.clone() if k is not None else torch.zeros(len(st[0]),2,dtype=torch.long)
  if k is not None:q[:,1]=self.order[k]
  x,c=encode(*st,q)
  y,p,_=self.net(x,c,trace=True)
  return (st[0],st[2],y.argmax(2)),p.transpose(1,2).flatten(2)
def enter(z,net):
 x,c=encode(*z,torch.zeros(len(z[0]),2,dtype=torch.long))
 if isinstance(net,Tap):return net.model.proj(torch.cat([x,c[:,None].expand(-1,4,-1)],2))
 return x
def runonce(base,p,active,dispatched,what):
 # All pathways take only the neutral command at runtime.
 x,c=encode(*base,torch.zeros(len(p),2,dtype=torch.long))
 if isinstance(what[0],Tap):
  m=what[0].model
  h=m.proj(torch.cat([x,c[:,None].expand(-1,4,-1)],2))
  if what[1]=='input':h=dispatched
  for j in range(3):
   h=m.layers[j%len(m.layers)](h)
   if what[1]=='all' or what[1]==j:h=dispatched if what[1]!='all' else dispatched.chunk(3,2)[j]
  y=m.final(h)
 else:
  def patch(j,q):
   if what[1]=='all':return dispatched.chunk(3,2)[j]
   if what[1]==j:return dispatched
   return q
  y=what[0](x,c,patch=patch)
 return base[0],base[2],y.argmax(2)
def select(p,raw,pick):
 if pick=='input':return raw
 if pick=='all':return p
 return p.chunk(3,-1)[pick]
@torch.inference_mode()
def prepare(net,name,s,start):
 N=len(start[0]);box=Neutral(net,N,s)
 f=Path(f'raw/tapcheck_bank_{name}_{s}.npz')
 if f.exists():db={k:torch.tensor(v) for k,v in np.load(f).items()}
 else:
  db=probe(box,start,N)
  row=torch.arange(N);loc=db['loc'];db['early']=enter(start,net)[row,loc]
  if isinstance(net,Tap):
   k=int(db['cycle'])
   a,_=trace(box.forward,start,k)
   b,_=trace(box.forward,start,k,int(db['swap']))
   c,_=trace(box.forward,start,k,int(db['rev']))
   d,_=trace(box.forward,c,k,int(db['swap']))
   db['earlywrite']=torch.stack([enter(st,net)[row,loc]for st in (a,b,c,d)],1)
  atomicnp(f,**db)
 loc=(start[0]==box.q[:,:1]).long().argmax(1)
 info=dict(cycle=int(db['cycle']),short=int(db['short']),reverse=int(box.order[db['rev']]==1),switch=int(box.order[db['swap']]==2),location=float((loc==db['loc']).float().mean()))
 return db,info
@torch.inference_mode()
def compare(net,name,s,k,w,db,info):
 fp=Path(f'raw/tapcheck_{name}_{s}_{k}_{w}.npz')
 if fp.with_suffix('.json').exists():return json.loads(fp.with_suffix('.json').read_text())
 start=states(4096,81672091+s)
 truth=start;ans=start
 box=Neutral(net,0,s);db2=dict(db)
 db2['key']=select(db['key'],db['early'],k)
 db2['write']=select(db['write'],db.get('earlywrite'),w)
 track=[];equal=[];reading=[];keeps=[];effects=[]
 for it in range(8):
  base,p=box.forward(ans)
  early=enter(ans,net)
  key=select(p,early,k);out=select(p,early,w)
  ix,speed=lookup(key,db2,4096,1)
  signal=pick(out,db2,'condition',ix,speed)
  nxt=runonce(ans,p,speed,signal,(net,w))
  if it==0:
   restore=runonce(ans,p,speed,out,(net,w))
   assert torch.equal(base[2],restore[2])
  y,act,q=step(truth[1].numpy(),truth[2].numpy(),0)
  reading.append((speed.numpy()==q).mean(1))
  truth=truth[0],truth[2],torch.tensor(y)
  track.append((truth[2]==nxt[2]).all(1).numpy())
  keeps.append(((nxt[2]==base[2]).numpy()|act).all(1))
  effects.append((((nxt[2]==truth[2]).numpy())|~act).all(1))
  ans=nxt
 z=np.stack(track)
 row=dict(model=name,seed=s,index=str(k),write=str(w),**info,keyDim=int(key.shape[-1]),outDim=int(out.shape[-1]),read=np.mean(reading[0]),first=z[0].mean(),whole=z.all(0).mean(),protect=np.mean(keeps[0]),intended=np.mean(effects[0]))
 atomicnp(fp,trace=z,read=np.stack(reading),protect=np.stack(keeps),correct=np.stack(effects))
 jdump(fp.with_suffix('.json'),row)
 return row
def main():
 rows=[]
 for s in range(4521,4526):
  for name in ['tiedAtt','threeAtt','p_noGate','state','replace','full']:
   net=getnet(name,s,'strongA')
   if name.endswith('Att'):net=Tap(net,'block')
   h=digest(net);start=states(4096,41334217+s)
   db,info=prepare(net,name,s,start)
   pairs=[('all','all'),(0,0),(1,1),(2,2),('input',2),('input','all'),(0,2)]
   if name.endswith('Att'):pairs.append(('input','input'))
   for i,w in pairs:
    a=compare(net,name,s,i,w,db,info)
    rows.append(a)
    print(s,name,i,w,round(a['whole'],4),flush=True)
   assert digest(net)==h
   dump('summary/B3_interfaces_seed.csv',rows)
   dump('summary/B3_interfaces.csv',agg(rows,['model','index','write'],list(rows[0])[4:]))
if __name__=='__main__':main()
