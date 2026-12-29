from softbuild import *
from teach_protocol import token_maps,direct,speeds
from teach_sensor import calibrate
from calmotion import index
def base(s):
 net=get(s)
 param=torch.tensor(np.load(f'raw/motif_{s}.npz')['param'])
 target=[];ids=[]
 for k in ['feedback','discover','train']:
  e=events(s,k);ids.append(index(net,e,param));target.append((e[:,2]-e[:,0])/2)
 y=torch.cat(target);slot=torch.cat(ids)
 means=torch.stack([y[slot==j].mean(0)for j in range(8)])
 p=calibrate(net,param,means,events(s,'feedback')[:1,:2])[-1]
 key=RawKey()(param)
 gap=1-((key@key.T)-torch.eye(8)).max()
 assert gap>0
 scale=torch.log(torch.tensor(7000.))/gap
 return key,p.flatten(1),param.flatten(1),scale
def programs(s):
 d=np.load(f'data/soft_text_{s}.npz')
 names=np.array([v+'向'+k for v in speeds for k in direct])
 guard=torch.tensor(np.stack([np.isin(names,q)for q in d['groups']]))
 rule=torch.from_numpy(parse(d['correct'].reshape(-1,8),names).reshape(-1,2,8))
 # Both tables are statements in the supplied program. The interpreter is never given a table of the 64 correct outcomes.
 return guard,rule
def orders(s):
 # Use the partially masked text experiment. Anonymous candidate indices, not the full-name assignment.
 d=np.load(f'raw/hybrid_{s}.npz')
 reorder=[list(d['dirs']).index(x)for x in direct]
 for j,(pred,donor) in enumerate(zip(d['pred'],d['source'])):
  for i,m in enumerate(['ordered','additive','first']):
   addr=pred[i,reorder].T.reshape(8)
   setup=dict(seed=s,world=(j//4)%16,donor=d['dirs'][donor],relation='shared'if j<64 else 'independent',observations=[128,512,2048,8192][j%4],method=m,source='canonical',lexicon=0,teacher='none',joint=0,write='calibrated')
   yield setup,addr
   if i==0 and j<64 and j%4==2:
    yield {**setup,'write':'unchanged'},addr
    # Aliases in the supplied program are canonicalized by a language-only teacher. No sensor is used for classification.
    for n,k,joint,t,v,lex in token_maps():
     if n in [0,5] or k not in ('answers','chat','q3','character','w2v','random'):continue
     yield {**setup,'source':'zh'if n<6 else'en','lexicon':n,'teacher':k,'joint':joint},addr[lex]
@torch.inference_mode()
def run():
 details=[];stats=[]
 for s in seeds:
  key,val,uncal,scale=base(s)
  guard,rule=programs(s)
  seen={};store=[]
  for meta,addr in orders(s):
   code=(*addr,int(meta['write']=='calibrated'))
   if code not in seen:seen[code]=len(store);store.append(code)
   details.append({**meta,'bank':seen[code]})
  # Compiler produces a small record of program matrices for each distinct remapping. No agent history is loaded.
  arrays={}
  for j,p in enumerate(store):
   idx=torch.tensor(p[:8]);book=val if p[-1]else uncal
   # Use a fixed row permutation keyed by program and sensor only. Actual emitted tensor shape 8x72,8x1,16x73,16x72.
   args=build_memory(key[idx],book[idx],guard,rule,714884+s)
   if j==0:
    base_args=args
    unique=[]
    # Use exact shared rows losslessly in the file. Flattening distinct rows can be much smaller than whole float arrays.
   for b,q in enumerate(args):
    x=q.numpy().reshape(-1,q.shape[-1])
    distinct,inv=np.unique(x,axis=0,return_inverse=True)
    assert len(distinct)<=16
    arrays[f'{j}_{b}_v']=distinct
    arrays[f'{j}_{b}_r']=inv.reshape(q.shape[:2]).astype(np.uint8)
  atomicnp(f'models/coldmem_{s}.npz',scale=scale,count=len(store),**arrays)
  stats.append(dict(seed=s,scale=float(scale),distinct=len(store),bytesPer=4*sum(a[0].numel()for a in base_args),bytesFile=Path(f'models/coldmem_{s}.npz').stat().st_size))
  print(s,len(store),float(scale),flush=True)
 dump('summary/cold_scenarios.csv',details)
 dump('summary/cold_scale.csv',stats)
if __name__=='__main__':run()
