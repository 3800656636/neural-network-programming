from sensor import *
from teach_sensor import parse
from scipy.optimize import linear_sum_assignment as assign
torch.set_num_threads(1)
def update(n,prefix,inputs,outputs,mentor,free=False):
 counts=np.zeros((n,8,8))
 example=np.arange(n)
 for t in range(prefix):counts[example,inputs[:,t],outputs[:,t]]+=1
 support=counts.copy()
 if mentor is not None:support[example[:,None],np.arange(8)[None],mentor]+=.75
 # Deterministic tie choice. The same pseudorandom tie-break is used for all methods.
 support+=np.random.default_rng(819968).random(support.shape)*1.e-6
 if free:return support.argmax(2)
 return np.stack([assign(-score)[1] for score in support])
def lecture(file,ordered):
 d=np.load(file);return parse(d['rules'],ordered)
def load_symbols(s,code):
 f=np.load(f'data/instructions_{s}_{code}.npz')
 return f['names'],parse(f['rules'],f['names'])
@torch.inference_mode()
def verify(net,key,write,obs):
 x=obs.flatten(0,1);inp=x[:,:2]
 idx=[]
 for h in inp.split(1024):idx.append(torch.cdist(net(h,True)[1].flatten(1),key.flatten(1)).argmin(1))
 idx=torch.cat(idx)
 predictions=[]
 for w in write:
  preds=torch.cat([net(h,program=w.expand(len(h),-1,-1))for h in inp.split(1024)])
  predictions.append((preds-x[:,2]).square().sum(1))
 errors=torch.stack(predictions,1)
 return idx.reshape(obs.shape[:2]).numpy(),errors.argmin(1).reshape(obs.shape[:2]).numpy(),errors
def run():
 for s in seeds:
  net=get(s);initial=digest(net)
  table=np.load(f'models/teach_{s}.npz')
  alignment=np.load(f'raw/cycle_{s}_shared_main.npz')['key']
  foreign=np.load(f'raw/cycle_{s}_independent_main.npz')['key']
  key=table['read']
  # Calibrated on archived anonymous transitions only, before the introduction of any new rule.
  cal=np.load(f'raw/caldrift_{s}.npz');bank=cal['train_value']
  raw=cal['train_centroid']
  bad=np.argsort(alignment)[foreign]
  wrongNames=np.random.default_rng(6411431+s).permutation(8)
  payload=dict(key=key,bank=bank,raw=raw,foreign=bad,random=wrongNames)
  obs=torch.from_numpy(np.load(f'data/closed_feedback_{s}.npz')['observations'])
  ori,goal,loss=verify(net,torch.tensor(key),torch.tensor(bank),obs)
  n=len(obs);audit=dict(ori=ori,goal=goal,loss=loss)
  for label in ['wrong','none','correct','sameSymbols']:
   if label=='none':draft=None
   else:
    names,draft=load_symbols(s,label)
    if label!='sameSymbols':assert np.array_equal(names,table['keys'])
   for m in [0,2,4,8,16,32,64]:
    if label in ('correct','sameSymbols')and m not in [0,64]:continue
    payload[f'{label}_{m}']=update(n,m,ori,goal,draft)
    if label in ['wrong','none']:
     payload[f'{label}Free_{m}']=update(n,m,ori,goal,draft,True)
  for route in ['foreign','random']:
   # First compile under an independently aligned dictionary, then convert to the anonymous bank's standard address order.
   order=payload[route]
   payload[route+'_0']=order[payload['correct_0'][:,np.argsort(order)]]
  assert digest(net)==initial
  atomicnp(f'raw/closed_alignment_{s}.npz',**audit)
  atomicnp(f'models/closed_program_{s}.npz',**payload)
  print('issue',s,len(payload),flush=True)
if __name__=='__main__':run()

