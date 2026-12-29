from qfeatures import *
from pace import Pacer
from transformers.cache_utils import DynamicCache
torch.set_num_threads(1)
def corpus(tok,mode,n=256,seed=239172,examples=6):
 r=np.random.default_rng(seed)
 two=mode.endswith('2');zh=mode.startswith('zh')
 def enc(v):return tok.encode(v,add_special_tokens=False)
 def asone(v):
  z=enc(v)
  if len(z)!=1:raise ValueError((v,z))
  return z[0]
 digits=[asone(str(i))for i in range(1,7)]
 let=list('ABCDEF');mid=list('GHIJKL')
 hdr=('根据表格填写编号。\n' if zh else 'Read the table and fill in the number.\n')
 if two:hdr=('先查字母对应，再查编号。\n' if zh else 'Use the first table, then the second, to find each number.\n')
 qleader=('答案\n' if zh else 'Answer\n')
 tail=('的编号是' if zh else ' =')
 def table(keys,vals,first=False):
  return ''.join(k+(' → 'if first else ' = ')+str(v)+'\n' for k,v in zip(keys,vals))
 ans=[]
 def one():
  v=r.permutation(6);f=r.permutation(6) if two else np.arange(6);ks=mid if two else let
  x,y,a,b=r.permutation(6)[:4]
  new=v.copy();new[x],new[y]=v[y],v[x]
  pre=hdr+(table(let,[mid[j]for j in f],True)+'\n' if two else '')
  start=pre+table(ks,v+1)
  alt=pre+table(ks,new+1)
  t=enc(start);z=enc(alt)
  loc=np.array([i for i,j in enumerate(t) if j in digits])
  assert len(loc)==len(let) and np.array_equal(np.where(np.array(t)!=z)[0],np.sort(loc[[x,y]]))
  assert np.array_equal(np.array(t)[loc],np.array(digits)[v])
  prompt=[qleader+l+tail for l in let]
  qs=[enc(q)for q in prompt]
  assert len(set(map(len,qs)))==1
  if len(ans)<examples:ans.append(dict(prefix=start,edited=alt,query=prompt,swap=[int(x),int(y)]))
  return dict(old=t,new=z,addr=loc[[x,y]],fake=loc[[a,b]],queries=qs,before=v[f],after=new[f],location=loc)
 d=[one()for _ in range(n)]
 batch={k:np.stack([o[k]for o in d])for k in d[0]}
 batch['digits']=digits
 return batch,ans
def modes():
 return ['intact','rerender','swapV','swapK','swapKV','lowV','midV','highV','wrongV','offsetV','donorV','donorK','donorKV','donorVspan','reset']
def change(k,v,ck,cv,code,l,pos,fake):
 if code in ['intact','reset']:return k,v
 if code=='rerender':return ck,cv
 if code in ('lowV','midV','highV') and l//8!=['lowV','midV','highV'].index(code):return k,v
 ii=fake if code=='wrongV'else (pos+1 if code=='offsetV'else pos)
 if code=='donorVspan':ii=torch.cat([pos,pos+1],1)
 ix=ii[:,None,:,None].expand(-1,k.shape[1],-1,k.shape[3])
 def apply(x,y):
  src=torch.gather(y if code.startswith('donor') else x,2,ix)
  if not code.startswith('donor'):src=src.flip(2)
  return x.scatter(2,ix,src)
 return (apply(k,ck) if 'K'in code else k,apply(v,cv) if 'V'in code else v)
@torch.inference_mode()
def evaluate(model,tok,mode,n=256,bs=16,test=False):
 f=Path(f'raw/H_q_{mode}.npz')
 if f.exists() and not test:return
 examples,txt=corpus(tok,mode,n)
 bank={};tic=time.time();pc=Pacer()
 print('start',mode,examples['old'].shape,examples['queries'].shape,flush=True)
 for b in range(0,n,bs):
  batch={k:to(v[b:b+bs],torch.long)for k,v in examples.items()if k!='digits'}
  digits=to(examples['digits'],torch.long)
  c=model.model(batch['old'],use_cache=True).past_key_values
  d=model.model(batch['new'],use_cache=True).past_key_values
  nq=batch['queries'].shape[1]
  q=batch['queries'].flatten(0,1)
  assert len(c)==len(d)==24
  for j,method in enumerate(modes()):
   def update(i):
    k,v=change(*c[i],*d[i],method,i,batch['addr'],batch['fake'])
    return k.repeat_interleave(nq,0),v.repeat_interleave(nq,0)
   mem=DynamicCache.from_legacy_cache(tuple(update(i)for i in range(len(c))))
   logits=model(q,past_key_values=mem,use_cache=True,logits_to_keep=1).logits[:,-1].float()
   pick=logits[:,digits]
   assert not torch.isnan(pick).any()
   top=logits.argmax(1)
   if test and method in ['intact','rerender']:
    pk='old' if method=='intact' else 'new'
    large=torch.cat([batch[pk].repeat_interleave(nq,0),q],1)
    alt=model(large,use_cache=False,logits_to_keep=1).logits[:,-1].float()
    print('joint',method,(alt[:,digits].argmax(1)==pick.argmax(1)).float().mean().item(),float((alt[:,digits]-pick).abs().max()),flush=True)
   bank.setdefault(method+'_scores',[]).append(cpu(pick.reshape(-1,nq,6)))
   bank.setdefault(method+'_unconstrained',[]).append(cpu(top.reshape(-1,nq)))
   del mem,logits
   if j%5==4:pc.tick((j+1)*16)
  assert np.array_equal(bank['intact_scores'][-1],bank['reset_scores'][-1])
  if b%64==0:print('edit',mode,b,round(time.time()-tic,2),flush=True)
 if not test:
  jdump(f'summary/H_q_{mode}.json',txt)
  atomicnp(f,**examples,**{k:np.concatenate(v)for k,v in bank.items()})
if __name__=='__main__':
 model,tok=loadq()
 def checksum(m):
  h=hashlib.sha256()
  for p in m.parameters():h.update(p.detach().view(torch.uint8).cpu().numpy().tobytes())
  return h.hexdigest()
 start=checksum(model)
 for mode in ['en1','zh1','en2','zh2']:
  evaluate(model,tok,mode,4,4,True)
  if 'test'not in sys.argv:evaluate(model,tok,mode)
 assert checksum(model)==start
 print('done',start,flush=True)


