"""Frozen native premise execution. No judge data or hidden response constants."""
import sys,os,time,hashlib
from pathlib import Path
sys.path.insert(0,'../program22')
from extract import load,encode_frames,torch,T,L,ar,np,P,json
from cluster import assign
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.28)
root=Path('semredo')
bank=np.load('../program25/PushT_hybrid_25.npz')
def digest(net):
 h=hashlib.sha256()
 for v in net.state_dict().values():h.update(ar(v).tobytes())
 return h.hexdigest()
def check():
 # Recompute structural matching and posterior from the archive (no new environment labels).
 f=np.load('../program25/align.npz');l=np.load('../program25/loop.npz')
 def rel(g):
  m=~np.eye(len(g),dtype=bool);v=g[m];a=np.zeros_like(g)
  a[m]=((v-v.mean())/v.std()).clip(-3,3);return a
 def soft(x):
  a=np.exp(x-x.max(1,keepdims=True));return a/a.sum(1,keepdims=True)
 w=bank['vectors'];A=rel(w@w.T);B=rel(f['edges'].mean(0))
 assert np.allclose(A,f['A'])and np.allclose(B,f['B'])
 u=f['U'];q=soft(u)
 for _ in range(60):
  new=.5*(q+soft(u+A@q@B/len(A)));res=np.max(abs(q-new));q=new
  if res<1e-7:break
 ix=np.argsort(-q,axis=1)[:,:8]
 assert np.array_equal(ix,bank['candidates'])
 n,b,off,direct,write,swap,other=l['cost'][0].transpose(2,0,1)
 effect=(write-b)/n.clip(1)
 scale=(abs(off-b).sum(1)/n.sum(1)).clip(1e-6)
 bonus=-np.clip(effect/scale[:,None],-1,1)*n/(n+16);bonus[n<5]=0
 adj=np.zeros_like(q);np.put_along_axis(adj,ix,bonus,1)
 posterior=soft(np.log(q)+adj)
 assert np.allclose(posterior,bank['post'],atol=1e-6)
 assert np.array_equal(l['flow'],bank['writes'])
 names=np.load('../program27/pair.npz')['names']
 assert np.array_equal(names,bank['names'][:3])
 assert np.allclose(np.load('../program27/pair.npz')['vocab'],w[:3])
 np.savez(root/'audit.npz',A=A,B=B,posterior=posterior,ix=ix,words=bank['names'])
 print('Graph, flow cache, prior write feedback and compiler vocabulary verified',flush=True)
def run(net,z,a,delta=None):
 ticks=[]
 def hook(m,ins,v):
  r=len(ticks);ticks.append(v)
  if delta is not None:
   v=v+delta[:,r]
   ticks[-1]=v;return v
 h=net.make.register_forward_hook(hook)
 try:p=net(z,a,1)[:,0]
 finally:h.remove()
 assert len(ticks)==5
 return p,torch.stack(ticks,1)
@torch.inference_mode()
def main():
 check()
 enc,tgt,net=load();orig=digest(net)
 read=torch.jit.load('../program26/PushT_Translator26.pt',map_location='cuda').eval()
 compile=torch.jit.load('../program27/PushT_Compiler27.pt',map_location='cuda').eval()
 bg=T(np.load(P/'data/train_bg.npy'));stats=json.load(open(P/'run/split.json'))
 mu,sd=T(stats['train_mean']),T(stats['train_std'])
 C=T(bank['original128']);L64=T(bank['centers']);parents=L(bank['parents'])
 words=bank['names'][:3].tolist()
 def labels(v):
  ids=assign(v.flatten(0,2),C)
  local=torch.isin(ids,parents)
  lid=assign(v.flatten(0,2),L64)
  lid=torch.where(local,lid,-1)
  return ids.view(-1,320),lid.view(-1,320)
 t=time.time()
 for k in range(0,216,8):
  file=root/'trace'/f'p{k}.npz'
  if file.exists():continue
  d=np.load(root/'input'/f'x{k}.npz')
  a=((T(d['a'])-mu)/sd).reshape(-1,4,6)
  rows=[]
  for style in [0,1]:
   z=encode_frames(enc,d['past'][:,style].copy(),bg).repeat_interleave(8,0)
   fut=d['observe'if k<24 else 'goals'][:,style].copy()
   y=encode_frames(tgt,fut,bg)
   base,v=run(net,z,a)
   assert v.shape==(64,5,64,120)
   if k==0:torch.testing.assert_close(base,net(z,a,1)[:,0],rtol=1e-5,atol=2e-6)
   ids,lid=labels(v);before=read(v)
   row=dict(parent=ids.to(torch.int16),local=lid.to(torch.int16),before=before)
   preds=[base];swaps=[];readback=[];ixs=[];length=[];allwrites=[]
   for j,word in enumerate(words):
    code=L([words.index(word)]*len(v))
    ix,val=compile(v,code);ix=ix.long()
    assert ix.shape==(64,12)and val.shape==(64,12,120)
    delta=torch.zeros_like(v).flatten(1,2).scatter_(1,ix[:,:,None].expand_as(val),val).view_as(v)
    pr,after=run(net,z,a,delta)
    preds.append(pr);readback.append(read(after))
    # Same 120-vectors, same inference ticks, shuffled spatial sites, no command change.
    swaps.append(run(net,z,a,delta.roll(31,2))[0])
    ixs.append(ix);length.append(val.norm(dim=-1));allwrites.append(val)
   pred=torch.stack(preds+swaps,1).reshape(8,8,7,-1)
   if k<24:cost=(pred-y[:,:,None]).square().mean(-1)
   else:cost=(pred[:,None]-y[:,:,None,None]).square().mean(-1)
   assert torch.isfinite(cost).all()
   row.update(cost=cost,readback=torch.stack(readback,1),address=torch.stack(ixs,1).short(),magnitude=torch.stack(length,1))
   if k==24:
    np.savez_compressed(root/f'sample{style}.npz',native=ar(v[:8]),writes=ar(torch.stack(allwrites,1)[:8]),z=ar(z[:8]),a=ar(a[:8]),pred=ar(pred[0]))
   rows.append({key:ar(value)for key,value in row.items()})
  np.savez_compressed(file,**{key:np.stack([r[key]for r in rows],1)if key=='cost'else np.stack([r[key].reshape(8,8,*r[key].shape[1:])for r in rows],1)for key in rows[0]})
  print(k,round(time.time()-t,1),flush=True)
 assert orig==digest(net)
 (root/'frozen.json').write_text(json.dumps(dict(before=orig,after=digest(net),torch=torch.__version__,gpu=torch.cuda.get_device_name(),words=words),ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()
