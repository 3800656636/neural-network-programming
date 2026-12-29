# E4/E5. A four-entry restitution law observed through noisy one-frame displacement spectra.
from base36 import *
S=[5401,5402,5403]
def gen(seed):return torch.Generator().manual_seed(seed)
def trace(bit,g,noise=.6):
 # 8 sensor cells facing into the corridor from the contacted wall.
 flat=bit.reshape(-1,1)
 width=.6+.45*torch.rand(len(flat),1,generator=g)
 light=.68+.6*torch.rand(len(flat),1,generator=g)
 return (light*torch.exp(-.5*((torch.arange(-2,6)-(flat+1))/width)**2)+noise*torch.randn(len(flat),8,generator=g)).reshape(*bit.shape,8)
def mlp(i,o):return nn.Sequential(nn.Linear(i,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,o))
def learn(s):
 torch.manual_seed(56432+s)
 g=gen(s+4401);n=16384
 # Explicit trial actions during calibration, no target bit labels for the evaluation worlds.
 bit=torch.randint(2,(n,),generator=g).float()
 obs=trace(bit,g)
 clf=mlp(8,1);opt=torch.optim.AdamW(clf.parameters(),lr=.003)
 for ix in torch.randint(n,(900,128),generator=g):
  l=F.binary_cross_entropy_with_logits(clf(obs[ix])[:,0],bit[ix])
  opt.zero_grad(set_to_none=True);l.backward();opt.step()
 nets={'classifier':clf}
 for typ in ['GAN','GANwrong']:
  D=mlp(9,1);G=mlp(13,8)
  od=torch.optim.Adam(D.parameters(),lr=.0009,betas=(.5,.99));og=torch.optim.Adam(G.parameters(),lr=.0009,betas=(.5,.99))
  for ix in torch.randint(n,(1150,128),generator=g):
   b=bit[ix,None];o=obs[ix];z=torch.randn(len(ix),12,generator=g)
   y=G(torch.cat([b,z],1))
   def call(x,a=b):return D(torch.cat([x,a],1))[:,0]
   loss=F.softplus(-call(o)).mean()+F.softplus(call(y.detach())).mean()
   if typ=='GANwrong':loss=loss+F.softplus(call(o,1-b)).mean()
   od.zero_grad(set_to_none=True);loss.backward();od.step()
   og.zero_grad(set_to_none=True);F.softplus(-call(y)).mean().backward();og.step()
  nets[typ]=D;nets['gen'+typ]=G
 torch.save({k:v.state_dict()for k,v in nets.items()},f'models/e5_{s}.pt')
 return {k:v.eval().requires_grad_(False)for k,v in nets.items()}
def raw(m,x):
 values={'classifier':m['classifier'](x)[...,0]}
 for k in ['GAN','GANwrong']:
  a=torch.ones_like(x[...,:1]);y=m[k](torch.cat([x,a],-1))-m[k](torch.cat([x,a*0],-1))
  values[k]=y[...,0]
 grid=torch.arange(-2,6);templ=lambda i:torch.exp(-.5*((grid-i)/.825)**2)
 # Convert differences in MSE to logits by calibration below.
 values['mse']=((x-templ(1)).square()-(x-templ(2)).square()).sum(-1)
 return values
def calibration(v,t):
 # Fit an intercept and nonnegative slope on separate known trial actions. Real test outcomes never enter this step.
 a=v.reshape(-1).numpy().astype('float64');t=t.flatten().numpy()
 X=np.column_stack([np.ones_like(a),a]);b=np.zeros(2)
 for _ in range(12):
  p=1/(1+np.exp(-np.clip(X@b,-30,30)))
  b-=np.linalg.solve(X.T@(X*(p*(1-p))[:,None])+np.eye(2)*.01,X.T@(p-t))
 if b[1]<0:b[:]=0.
 return b
def run():
 n=2048;rounds=16
 g=gen(584976)
 truth=torch.randint(2,(n,4),generator=g)
 obs=trace(truth[None].expand(rounds,-1,-1),g);mask=truth.float()*2-1
 idx=F.one_hot(torch.randint(4,(n,),generator=g),4).bool()
 rand=torch.randint(2,truth.shape,generator=g).float()*2-1
 priors={'correct':mask,'oneWrong':mask*torch.where(idx,-1,1),'contradictAll':-mask,'unrelated':rand,
         'strongWrong':-mask*4.,'partial':mask*torch.tensor([1.,1.,0.,0.]),'highNoise':mask+torch.randn(n,4,generator=g)*3}
 rows=[];out={'truth':truth,'obs':obs,'idx':idx}
 evidence=[];calrows=[]
 for s in S:
  m=learn(s);cal=gen(61000+s)
  known=torch.randint(2,(4096,),generator=cal)
  vcal=raw(m,trace(known,cal));test=raw(m,obs)
  d={}
  for k,vc in vcal.items():
   a,b=calibration(vc,known)
   d[k]=(a+b*test[k]).clamp(-8.,8.)
   calrows.append(dict(seed=s,mode=k,bias=a,scale=b,correct=float(((d[k]>0)==truth.bool()).float().mean())))
  evidence.append(d)
  print('trained',s,calrows[-4:],flush=True)
 for j,s in enumerate(S):
  d=evidence[j]
  d['ensemble']=torch.stack([u['classifier'] for u in evidence]).mean(0)
  d['none']=torch.zeros_like(d['mse'])
  d['observedExact']=mask[None].expand_as(d['mse'])*20
  d['unseen']=d['ensemble']*torch.tensor([1.,1.,1.,0.])
  for k,v in d.items():
   if k not in ['ensemble','none','observedExact','unseen']:out[f'{s}_{k}']=v
   if j==0:out[k]=v
   for name,prior in priors.items():
    out['prior_'+name]=prior
    hit0=(prior>0)==truth.bool();pos=(prior>0);stable=hit0.clone()
    for r in [0,1,2,4,8,16]:
     vote=prior*2+v[:r].sum(0)
     hit=(vote>0)==truth.bool()
     rows.append(dict(seed=s,mode=k,prior=name,round=r,observations=r*(3 if k=='unseen' else 0 if k=='none' else 4),bit=float(hit.float().mean()),table=float(hit.all(1).float().mean()),retained=float(hit[hit0].float().mean()) if hit0.any() else '',fixed=float(hit[~hit0].float().mean()) if (~hit0).any() else '',hiddenBit=float(hit[:,3].float().mean())))
 dump('summary/E5_calibration.csv',calrows);dump('summary/E45_seed.csv',rows)
 from collections import defaultdict
 d=defaultdict(list)
 for r in rows:d[(r['mode'],r['prior'],r['round'])].append(r)
 dump('summary/E45.csv',[{k:(v[0][k] if k in ('mode','prior','round','observations') or v[0][k]=='' else np.mean([r[k] for r in v])) for k in list(rows[0])[1:]} for v in d.values()])
 atomicnp('raw/E45.npz',**out)
if __name__=='__main__':run()

