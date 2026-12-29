from sensor import *
import relate as R
@torch.inference_mode()
def compile_table(s):
 t={};keys=None
 for setting,m in [('shared','main'),('shared','anonymousOnly'),('shared','restart'),('independent','main'),('uniform','main')]:
  z=np.load(f'raw/cycle_{s}_{setting}_{m}.npz')
  k=z['order'];assert keys is None or np.array_equal(k,keys)
  if keys is None:keys=k
  tag=m if setting=='shared' else setting
  t[tag]=z['code']
  if tag=='main':
   motifs=np.load(f'raw/motif_{s}.npz')['param']
   t['prototype']=motifs[z['hybrid6144']]
   t['swap']=z['code'][np.roll(np.arange(8),1)]
   t['last']=z['code'];t['frozen']=z['code']
   t['mean']=np.tile(z['code'].mean(1,keepdims=True),(1,3,1))
   t['reverse']=z['code'][:,::-1]
 atomicnp(f'models/commands_{s}.npz',keys=keys,**t)
def draw(N,L,seed):
 r=np.random.default_rng(seed);row=r.integers(8,size=N);out=[row]
 for _ in range(1,L):
  row=(row+r.integers(1,8,size=N))%8;out.append(row)
 return np.stack(out)
@torch.inference_mode()
def enact(s,order,methods):
 # Network and command table only. No direction chart, motion labels or desired increments are supplied.
 model=get(s);h0=events(s,'held')[:order.shape[1],:2]
 tracks={}
 for mode,code in methods.items():
  h=h0.clone();state=[h[:,1]]
  for op in order:
   act=code[op]
   if mode=='last':
    raw=model(h,True)[1];raw[:,2]=act[:,2];act=raw
   next=model(h,program=act if mode!='frozen' else None)
   state.append(next);h=torch.stack([h[:,1],next],1)
  tracks[mode]=torch.stack(state)
 return tracks
def grade(s,names,order,tracks,where):
 # Independent evaluation after all trajectories have been produced, including negatives.
 v=np.load(f'data/vault_{s}.npz');y=np.load(f'data/judge_stories_{s}.npz')['vocabulary']
 motion=torch.tensor(v['movement'][np.argsort(y)]@v['axes'],dtype=torch.float32)
 assert np.array_equal(np.sort(y),names)
 target=motion[order];rows=[];keep={'order':order}
 for tag,z in tracks.items():
  d=z[1:]-z[:-1];err=(d-target).norm(dim=2)
  outcome=(torch.cdist(d,motion)==torch.cdist(d,motion).amin(2,keepdim=True)).long().argmax(2)
  same=outcome==torch.tensor(order)
  total=(z[1:]-z[0]-target.cumsum(0)).norm(dim=2)
  for l in [1,2,4,8,16]:
   if l>len(order):continue
   run=err[:l].max(0).values
   rows.append(dict(seed=s,mode=tag,length=l,n=len(run),next=float((err[l-1]<=.1).float().mean()),full=float((run<=.1).float().mean()),tight=float((run<=.05).float().mean()),loose=float((run<=.20).float().mean()),tickName=float(same[:l].float().mean()),allNames=float(same[:l].all(0).float().mean()),endMean=float(total[l-1].mean()),endP95=float(torch.quantile(total[l-1],.95)),withinEnd=float((total[l-1]<=.10).float().mean())))
  keep[tag+'_err']=err;keep[tag+'_path']=z[:,:16];keep[tag+'_names']=outcome
 atomicnp(f'raw/{where}_{s}.npz',**keep)
 return rows
def main():
 rows=[];order=draw(2048,16,4929118)
 for s in seeds:
  compile_table(s)
  z=np.load(f'models/commands_{s}.npz')
  methods={k:torch.from_numpy(z[k].copy())for k in z.files if k!='keys'}
  tracks=enact(s,order,methods)
  rows+=grade(s,z['keys'],order,tracks,'C_deploy')
 dump('summary/C_deploy_seed.csv',rows)
 agg=R.agg(rows,['mode','length'],list(rows[0])[4:])
 dump('summary/C_deploy.csv',agg)
 for r in agg:
  if r['length']==16:print(r['mode'],np.round([r[k]for k in ['full','tight','loose','allNames','endMean','endP95']],4))
if __name__=='__main__':main()
