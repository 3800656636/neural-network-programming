from bank import *
from guide import inputs,guide,apply as align_pos
@torch.inference_mode()
def forecast(key,pack='dev_cam'):
 m,w,D,t=load_bank(key)
 d=read(M/f'align_{key}.json')
 z=tensors(np.load(M/f'{pack}_z.npy'))
 x,a=inputs(z)
 prog=tensors(d['nodes']);text=tensors(np.stack([wordgraph(TERMS[name])for name in d['proposals']]))
 for src,graph in [('matched',prog),('text',text)]:
  for gain in [1.,1.4]:
   l=[];ratios=[];s=[]
   for u,v in zip(x.split(5),a.split(5)):
    c=candidates(m,u,v,t)
    g,r,_=emit(m,w,D,repeat(u,2),repeat(v,2),graph.repeat(len(u),1,1),gain=gain)
    y,cost=decide(repeat(c,2),g,r)
    l.append(y.reshape(-1,2).cpu().numpy());ratios.append((cost/cost[:,2:].clamp_min(1e-9)).reshape(-1,2,3).cpu().numpy())
    s.append((g-r[:,None]).square().mean((1,2,3)).cpu().numpy())
   ids=np.concatenate(l);cost=np.concatenate(ratios)
   print(key,src,gain,'accurate',(ids==np.arange(2)).mean(0),'mean ratios',cost.mean(0).round(2),'patterns',np.unique(ids,axis=0,return_counts=True))
if __name__=='__main__':
 import sys
 for key in sys.argv[1]:forecast(key)

