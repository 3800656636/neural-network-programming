from world import *
class Planner(nn.Module):
 def __init__(self,d,k):
  super().__init__()
  self.inputs=nn.Linear(d,48)
  self.context=nn.Parameter(.1*torch.randn(1,3,48))
  self.sequence=nn.Sequential(*[nn.TransformerEncoderLayer(48,4,96,0.,batch_first=True,norm_first=True,activation='gelu')for j in range(2)])
  self.head=nn.Sequential(nn.Flatten(),nn.Linear(144,64),nn.GELU(),nn.Linear(64,k))
 def forward(self,x):
  return self.head(self.sequence(self.inputs(x)+self.context))
def basis(P,Y):
 ix={tuple(p):i for i,p in enumerate(P)}
 sm=np.array([[ix[tuple(np.where(np.arange(3)==j,p,-1))]for j in range(3)]for p in P])
 pm=np.array([[ix[tuple(np.where(np.arange(3)!=j,p,-1))]for j in range(3)]for p in P])
 return Y[sm],Y[pm].sum(1)-Y[sm].sum(1)
def data(n):
 a=np.load(n+'.npz');tab=np.load(n+'_train.npz')
 P,Y,known,pool,test=[tab[x]for x in ['P','Y','known','pool','test']]
 K=len(a['c']);units=a['sub'];s=Y[known].std(0).clip(1e-6)
 Z=Y/s
 single,pair=basis(P,Z);add=single.sum(1)
 features=[single,(P>=0)[:,:,None].astype('f')]
 for f in ['dev_add','dev_remove']:
  H=a[f];H=H/np.maximum(abs(H).max(0),1e-6)
  features.append(np.vstack([H,H[:1]*0])[P])
 x=np.concatenate(features,2)
 return P,Y,known,pool,test,K,units,s,Z,add,pair,x
def learn(n):
 P,Y,known,pool,test,K,units,s,Z,add,pair,x=data(n)
 assert not np.isfinite(Y[test]).any()
 assert not set(map(tuple,np.sort(P[pool],1)))&set(map(tuple,np.sort(P[test],1)))
 torch.manual_seed(154);X=T(x);models=[Planner(x.shape[2],K+2).to(device)for _ in range(2)]
 opts=[torch.optim.AdamW(m.parameters(),lr=.002)for m in models]
 pred=dict(linear=add[test]*s,pairs=pair[test]*s)
 A=known.copy();remain=pool.copy();record=[]
 rng=np.random.default_rng(154)
 for r in range(4):
  target=T((Z[A]-add[A]));obs=X[A]
  forecast=[]
  for m,o in zip(models,opts):
   m.train()
   for step in range(220 if r==0 else 100):
    b=torch.randint(len(A),(128,),device=device)
    loss=(m(obs[b])-target[b]).square().mean()
    o.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
   m.eval()
   with torch.no_grad():forecast.append(ar(m(X))+add)
  yp=np.mean(forecast,0)
  pred['T'+str(r)]=yp[test]*s
  if r==3:break
  # Query the frozen-network feedback cache only for selected sequences.
  high=[]
  for j in units:
   ok=remain[(P[remain]!=j).all(1)]
   if len(ok):high.append(ok[yp[ok,j].argmax()])
  uncertainty=np.mean((forecast[0][remain]-forecast[1][remain])**2,1)
  high+=list(remain[np.argsort(-uncertainty)[:8]])
  high+=list(rng.permutation(remain))
  fresh=list(dict.fromkeys(high))[:32]
  record.append(fresh);A=np.r_[A,fresh];remain=np.setdiff1d(remain,fresh)
 np.savez_compressed(n+'_forecast.npz',record=record,**pred)
 torch.save([m.state_dict()for m in models],n+'_planner.pt')
 print(n,len(A),flush=True)
if __name__=='__main__':
 for n in names:learn(n)
