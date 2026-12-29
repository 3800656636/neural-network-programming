from qedit import *
import string
PSET=np.array(list(itertools.permutations(range(6))))
def textset(tok,lang,plan):
 # Input letters and table elements. No answers are appended at test.
 def enc(v):return tok.encode(v,add_special_tokens=False)
 zh=lang=='zh'
 def fmt(table):
  t=len(table)
  h=('根据表格填写编号。\n' if zh else 'Read the table and fill in the number.\n')
  if t>1:h=('按顺序查每张表，最后查编号。\n' if zh else 'Use each table in order to find the final number.\n')
  for i,row in enumerate(PSET[table]):
   if i:h+='\n'
   for k,v in enumerate(row):
    a=string.ascii_uppercase[k+i*6]
    h+=a+(' = '+str(1+v) if i==t-1 else ' → '+string.ascii_uppercase[v+(i+1)*6])+'\n'
  return h
 intro=('答案\n' if zh else 'Answer\n')
 q=[enc(intro+a+' = ')for a in 'ABCDEF']
 dig=[enc(str(i))[0]for i in range(1,7)]
 data=np.stack([enc(fmt(pr))for pr in plan])
 positions=np.where(np.isin(data[0],dig))[0];assert len(positions)==6
 assert np.array_equal(data[:,positions],np.array(dig)[PSET[plan[:,-1]]])
 assert all(tok.decode(row).endswith('= ')for row in q)
 return data,positions,np.stack(q),np.array(dig)
def answer(model,c,q,dig):
 res=model(q,past_key_values=c,use_cache=True,logits_to_keep=1).logits[:,-1].float()
 return torch.stack([res[:,dig].argmax(-1),res.argmax(-1)],1)
def modify(base,loc,idx,kind):
 b=len(idx)
 def remap(x,part):
  v=x.expand(b,-1,-1,-1)
  if part not in kind:return v
  block=v[:,:,loc]
  new=torch.gather(block,2,idx[:,None,:,None].expand(-1,v.shape[1],-1,v.shape[3]))
  return v.index_copy(2,loc,new)
 return [(remap(k,'K'),remap(v,'V'))for k,v in base]
def invoke(model,kv,q,digits,nq=6):
 cache=DynamicCache.from_legacy_cache(tuple((k.repeat_interleave(nq,0),v.repeat_interleave(nq,0))for k,v in kv))
 return answer(model,cache,q,digits).reshape(-1,nq,2)
def randomprograms(n=4096):
 return np.random.default_rng(8812314).integers(0,len(PSET),size=(n,32))
@torch.inference_mode()
def run(model,tok,lang,nq=6):
 fp=Path(f'raw/H_chain_{lang}.npz')
 if fp.exists():return
 arr,ii,query,digs=textset(tok,lang,np.arange(len(PSET))[:,None])
 loc=to(ii);dig=to(digs)
 basis=model.model(to(arr[:1]),use_cache=True).past_key_values
 base=[basis[i]for i in range(len(basis))]
 cachebytes=sum(2*x.numel()*x.element_size()for x,v in base)
 pace=Pacer();info={};tic=time.time()
 def save(k,t):info.setdefault(k,[]).append(cpu(t))
 for b in range(0,len(arr),20):
  sl=slice(b,b+20)
  task=to(PSET[sl]);q=to(query).repeat(len(task),1)
  for k in ['V','K','KV']:
   save(k,invoke(model,modify(base,loc,task,k),q,dig))
  truth=model.model(to(arr[sl]),use_cache=True).past_key_values
  save('text',invoke(model,[truth[i]for i in range(len(truth))],q,dig))
  pace.tick((b//20+1)*16)
  if b%120==0:print('primitive',lang,b,round(time.time()-tic,2),flush=True)
 # All subprograms are provided, with no furnished intermediate answers.
 plans=randomprograms()
 for stage in [2,4]:
  a,_,query2,_=textset(tok,lang,plans[:256,:stage])
  assert np.array_equal(query2,query)
  for b in range(0,len(a),16):
   c=model.model(to(a[b:b+16]),use_cache=True).past_key_values
   q=to(query).repeat(len(a[b:b+16]),1)
   save(f'atOnce{stage}',invoke(model,[c[i]for i in range(len(c))],q,dig))
   pace.tick((b//16+1)*16)
  print('joint',lang,stage,round(time.time()-tic,2),flush=True)
 # Rerun selected chains through the model, with stage t receiving the actual previous answer.
 for b in range(0,64,16):
  step=to(np.tile(np.arange(6),(16,1)));trace=[]
  for j in range(8):
   ids=to(PSET[plans[b:b+16,j]])
   q=to(query)[step].flatten(0,1)
   out=invoke(model,modify(base,loc,ids,'V'),q,dig)
   step=out[:,:,0]
   trace.append(out)
   pace.tick((j+1)*16)
  save('served',torch.stack(trace,1))
  print('repeat',lang,b,round(time.time()-tic,2),flush=True)
 atomicnp(fp,plans=plans,table=PSET,digit=digs,basis=arr[0],query=query,addresses=ii,cachebytes=cachebytes,**{k:np.concatenate(v)for k,v in info.items()})
if __name__=='__main__':
 model,tok=loadq()
 for language in ('en','zh'):run(model,tok,language)

