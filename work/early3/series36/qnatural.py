from qteacher import *
import qfeatures,re
from qsource import PATH,digest
from transformers import StoppingCriteria,StoppingCriteriaList
class PaceCheck(StoppingCriteria):
 def __init__(self,n):
  self.p=Pacer();self.n=n
 def __call__(self,input_ids,scores,**kwargs):
  self.p.tick(input_ids.size(1)-self.n)
  return torch.zeros(input_ids.size(0),device=input_ids.device,dtype=torch.bool)
@torch.inference_mode()
def main():
 cfg=json.loads((PATH/'source.json').read_text())
 assert digest(PATH/'model.safetensors')==cfg['files']['model.safetensors']['lfs']['sha256']
 qfeatures.QPATH=PATH
 model,tok=loadq()
 tok.padding_side='left'
 texts,meta=build()
 msgs={}
 for t,(label,_)in zip(texts,meta):
  if not label.startswith('op_'):continue
  msgs.setdefault(label,[]).append(t.replace('所以箭头朝',''))
 rows=[]
 def get_label(t):
  # Accept only one final direction with small punctuation or an optional prefix.
  m=re.fullmatch(r'(?:答案是|答案|方向|朝|向|为|：|:|\s|\*)*([右左上下])(?:方|面|边|。|！|\!|\.|\s|\*)*',t.strip())
  return m.group(1) if m else ''
 for enabled in [False,True]:
  path=Path('raw/Q3_final_'+str(int(enabled))+'.json')
  part=json.loads(path.read_text())if path.exists()else []
  keys=list(msgs)
  for b in range(len(part),len(keys),12):
   chosen=keys[b:b+12]
   prompts=[tok.apply_chat_template([dict(role='user',content=msgs[name][(b+h)%4])],add_generation_prompt=True,enable_thinking=enabled,tokenize=False)for h,name in enumerate(chosen)]
   batch=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to(model.device)
   n=batch.input_ids.size(1)
   ids=model.generate(**batch,max_new_tokens=768 if enabled else 32,use_cache=True,do_sample=False,temperature=None,top_p=None,top_k=None,pad_token_id=tok.pad_token_id,stopping_criteria=StoppingCriteriaList([PaceCheck(n)]))[:,n:].cpu().tolist()
   for j,(code,seq)in enumerate(zip(chosen,ids)):
    end=tok.convert_tokens_to_ids('</think>')
    if enabled:
     if end in seq:final=seq[len(seq)-seq[::-1].index(end):]
     else:final=[]
    else:final=seq
    a=get_label(tok.decode(final,skip_special_tokens=True))
    part.append(dict(prompt=code,thinking=enabled,order=(b+j)%4,valid=bool(a),answer=a))
   jdump(path,part)
   print(enabled,len(part),sum(t['valid']for t in part),flush=True)
  rows+=part
 dump('summary/H_natural_words.csv',rows)
 d=np.load('raw/H_teacher_q3.npz')
 for enabled,title in [(False,'direct'),(True,'long')]:
  store={k:d[k]for k in d.files if k.startswith('term__')}
  for t in rows:
   if t['thinking']!=enabled:continue
   k=t['prompt'];bonus=(np.array(list(w.direct))==t['answer']).astype(float)
   store[k]=bonus+.001*d[k]
  atomicnp(f'raw/H_teacher_{title}.npz',**store)
if __name__=='__main__':main()
