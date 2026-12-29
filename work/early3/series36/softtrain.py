from translate import *
from base36 import graphlearn
torch.set_num_threads(1)
def layout():
 return [(v,t,ns)for v,t,ns in [('word',8,0),('word',8,1),('word',8,2),('random',8,0),('word',6,0)]]
def fname(s,v,n,r):return f'models/softreader_{s}_{v}_{n}_{r}.pt'
def initial(s,v,n,r):
 torch.manual_seed(8417241+s+139*r)
 A=Translator(24,3,24,1,h=32)
 B=Translator(200,2,24,1,h=32)
 return A,B
def unit(m,x):return F.normalize(m(x).squeeze(1),dim=-1)
def train(s,v,n,r):
 f=Path(fname(s,v,n,r))
 if f.exists():return
 # Only the discover collection and anonymous bilingual map are loaded for fitting.
 z=np.load(f'raw/cycle_{s}_shared_main.npz')
 a=np.load(f'raw/motif_{s}.npz');idx=indices(z['order'])
 row=torch.from_numpy(np.argsort(z['key'])[a['discover']])
 allow=torch.ones(8,dtype=torch.bool)if n==8 else ~held(s,idx)
 keep=allow[row]
 p=torch.from_numpy(np.load(f'raw/anonymous_{s}.npz')['discover_all'])[keep].cuda()
 C=embedding(v,s)[idx,0][allow].cuda()
 y=allow.long().cumsum(0)[row[keep]].cuda()-1
 A,B=initial(s,v,n,r);net=nn.ModuleList([A,B]).cuda()
 def objective(i):
  pred=unit(A,p[i]);key=unit(B,C)
  return F.cross_entropy(14*(pred@key.T),y[i])
 score=graphlearn(net,objective,520,64,len(y),1516874+s+r*27323,lr=.0025,clip=1.)
 with torch.no_grad():
  k=unit(B,C);pred=unit(A,p)@k.T
  hit=(pred.argmax(-1)==y).float().mean().item()
  assert np.isfinite(score)
  print(s,v,n,r,npar(A),npar(B),round(hit,4),flush=True)
  torch.save(dict(model=net.state_dict(),s=s,v=v,n=n,r=r,score=score,trainHit=hit,readParam=npar(A),compilerParam=npar(B)),f)
if __name__=='__main__':
 for s in seeds:
  for a in layout():train(s,*a)

