from sr_native import *
from stats36 import write
o=Path('lex2')
def parts(k):
 return np.load(o/'cache'/f'v{k}.npz')
def codes(c,v):return assign(v.flatten(0,2),c).reshape(v.shape[:-1])
def getreader():
 return torch.jit.load('../program26/PushT_Translator26.pt',map_location='cuda').eval()
def getrows(net,d,style):
 z=T(d['z'][style]).repeat_interleave(16,0);a=T(d['a'])
 return z,a,run(net,z,a)
@torch.inference_mode()
def extract():
 enc,tgt,net=load();orig=digest(net);reader=getreader()
 stat=json.load(open(P/'run/split.json'));mu,sd=T(stat['train_mean']),T(stat['train_std'])
 bg=T(np.load(P/'data/train_bg.npy'))
 C=T(bank['original128']);c=T(bank['centers']);g=L(bank['parents'])
 t=time.time()
 for k in range(0,896,8):
  f=o/'cache'/f'v{k}.npz'
  if f.exists():continue
  fn=o/'in'/f'x{k}.npz'
  for _ in range(150):
   if (o/'in'/f'x{k+8}.npz').exists() or (k==888 and fn.exists()):break
   time.sleep(1)
  data=np.load(fn)
  a=((T(data['a'])-mu)/sd).reshape(-1,4,6)
  rows=[]
  for s in [0,1]:
   z=encode_frames(enc,data['past'][:,s].copy(),bg)
   y=data['future'][:,s].copy()
   if k>=640:y=y[:,-1:]
   y=torch.cat([encode_frames(tgt,b,bg)for b in np.array_split(y,2)])
   h=z.repeat_interleave(16,0)
   pred,v=rollout(net,h,a)
   p=nodes(v,C,c,g)
   r=reader(v[:,:5].contiguous())
   rows.append(dict(z=ar(z),y=ar(y),pred=ar(pred),v=ar(v[:,:5].half()),parent=ar(p[0].short()),local=ar(p[1].short()),read=ar(r)))
  np.savez(f,a=ar(a),**{key:np.stack([v[key]for v in rows])for key in rows[0]})
  if k%64==0:print(k,round(time.time()-t,2),flush=True)
 assert orig==digest(net)
 (o/'identity.json').write_text(json.dumps(dict(before=orig,after=digest(net),gpu=torch.cuda.get_device_name())))
def nodes(v,C,c,g):
 ix=codes(C,v);mask=torch.isin(ix,g);loc=torch.full_like(ix,-1)
 if mask.any():loc[mask]=assign(v[mask],c)
 return ix,loc
def rollout(net,z,a):
 calls=[]
 h=net.make.register_forward_hook(lambda m,x,v:calls.append(v))
 try:y=net(z,torch.cat([a,a[:,-1:]],1),2)
 finally:h.remove()
 assert len(calls)==10
 return y,torch.stack(calls,1)
if __name__=='__main__':extract()
