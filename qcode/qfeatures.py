from base36 import *
os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
QPATH=Path(os.environ.get('QWEN_LOCAL','../../../../https-www-alphaxiv-org-pdf-2612/work/qwen')).resolve()
def loadq(device='cuda'):
 from transformers import AutoModelForCausalLM,AutoTokenizer
 tok=AutoTokenizer.from_pretrained(QPATH,local_files_only=True)
 if tok.pad_token_id is None:tok.pad_token=tok.eos_token
 model=AutoModelForCausalLM.from_pretrained(QPATH,local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16 if device=='cuda' else torch.float32,attn_implementation='sdpa').eval().requires_grad_(False)
 model.to(device)
 print('LLM',model.__class__,npar(model),model.device,model.dtype,flush=True)
 return model,tok
def label(i):
 return f'{i//4}号位，向'+('左' if i%4<2 else '右')+('快行' if i%2 else '慢行')
def pairs():
 return [f'初态为{label(a)}，终态为{label(b)}。'for a in range(96)for b in range(96)]
@torch.inference_mode()
def encode(model,tok,sentences,bs=64):
 from pace import Pacer
 out=[];step=Pacer()
 for j in range(0,len(sentences),bs):
  input=tok(sentences[j:j+bs],padding=True,return_tensors='pt',add_special_tokens=False).to(model.device)
  hidden=model.model(**input,use_cache=False,return_dict=True).last_hidden_state
  v=hidden[torch.arange(len(hidden),device=model.device),input.attention_mask.sum(1)-1]
  out.append(v.float().cpu().numpy())
  step.tick(16*(j//bs+1))
 return np.concatenate(out)
def main():
 model,tok=loadq()
 t=time.time();txt=pairs()
 fp=QPATH/'model.safetensors'
 with open(fp,'rb')as f:key=hashlib.file_digest(f,'sha256').hexdigest()
 x=encode(model,tok,txt)
 assert np.isfinite(x).all()
 np.save('data/qpairs.npy',x.astype('float16'))
 jdump('summary/Q_info.json',dict(sha256=key,arch=model.__class__.__name__,params=npar(model),size=fp.stat().st_size,shape=x.shape,example=txt[0],last=txt[-1],seconds=time.time()-t,tokenizer=tok.__class__.__name__))
 print(x.shape,'sec',time.time()-t,flush=True)
if __name__=='__main__':main()
