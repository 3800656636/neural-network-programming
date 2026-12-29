from qfeatures import *
import wordset as w
from pace import Pacer
def build():
 queries=[]
 jobs=[]
 def ask(item,opts,prompt):
  for d in range(len(opts)):
   letters=opts[d:]+opts[:d]
   text=prompt.format('、'.join(letters))
   queries.append(text);jobs.append([item,len(opts)])
 for i,row in enumerate(w.aliases):
  for j,word in enumerate(row):
   term='运动的方向'if j<4 else '运动的快慢'
   ask(f'term_{i}_{j}',w.direct if j<4 else w.speeds,'请把词语对应到'+term+'。只答一个字，从{}中选择。\n词语是“'+word+'”。答案是')
 for i,line in enumerate(w.opwords):
  for j,operation in enumerate(line):
   for m,d in enumerate(w.direct):
    ask(f'op_{i}_{j}_{m}',w.direct,'判断箭头最后的方向。只能从{}中选择一个字。\n箭头原来朝'+d+'，现在'+operation+'。所以箭头朝')
 return queries,jobs
@torch.inference_mode()
def query(mode='answers'):
 if mode=='q3':
  import qfeatures
  from qsource import PATH,digest
  conf=json.loads((PATH/'source.json').read_text())
  assert digest(PATH/'model.safetensors')==conf['files']['model.safetensors']['lfs']['sha256']
  qfeatures.QPATH=PATH
 model,tok=loadq()
 texts,meta=build()
 if mode in ('chat','q3'):
  texts=[tok.apply_chat_template([dict(role='user',content=q.replace('所以箭头朝','').replace('答案是',''))],add_generation_prompt=True,tokenize=False,**({'enable_thinking':False} if mode=='q3' else {})) for q in texts]
 vec={};pc=Pacer()
 for name in [w.direct,w.speeds]:
  ids=[tok.encode(a,add_special_tokens=False) for a in name]
  assert all(len(a)==1 for a in ids)
  vec[len(name)]=to(np.array(ids)[:,0])
 res={};trace=[]
 # Save independent texts, candidate likelihoods and the open-vocabulary first token.
 for j in range(0,len(texts),24):
  t=texts[j:j+24];labels=meta[j:j+24]
  batch=tok(t,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
  assert tok.padding_side=='right'
  z=model.model(**batch,use_cache=False).last_hidden_state
  logit=model.lm_head(z[torch.arange(len(t),device='cuda'),batch.attention_mask.sum(1)-1]).float()
  uncon=logit.argmax(1).cpu().tolist()
  for ix,(name,nt)in enumerate(labels):
   q=F.log_softmax(logit[ix,vec[nt]],0)
   res.setdefault(name,[]).append(cpu(q))
   trace.append(dict(question=t[ix],key=name,open=tok.decode([uncon[ix]]),choices=w.direct if nt==4 else w.speeds,logProb=cpu(q).tolist()))
  pc.tick((j//24+1)*16)
 jdump('raw/Qteacher_'+('prompts' if mode=='answers' else mode)+'.json',trace)
 means={k:np.stack(v).mean(0)for k,v in res.items()}
 results={}
 for k,v in means.items():
  if k.startswith('op'):
   results[k]=v
  else:
   i,j=map(int,k.split('_')[1:]);results['term__'+w.aliases[i][j]]=v
 atomicnp('raw/H_teacher_'+mode+'.npz',**results)
 print(len(texts),len(results),flush=True)
if __name__=='__main__':query(sys.argv[1] if len(sys.argv)>1 else 'answers')
