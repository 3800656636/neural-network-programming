"""Post-primary comparisons. Identical motion primitives, same 50 matched initial states.
A caller that knows the primitive IDs and the requested coefficient is a strong bypass.
"""
from mix import *
from guide import source,fit_guide
def fit_camera():
 z,t,_=source('A')
 return fit_guide(z.mean(1),t)
@torch.inference_mode()
def run_baselines():
 torch.manual_seed(13312)
 cfg=read(L/'plan/baseline.json')
 net=encoder()
 pca=torch.load('weights/project.pt',weights_only=True,map_location='cuda')
 ref=fit_camera()
 vocabulary=read(M/'align_A.json')['proposals']
 assert vocabulary==['移放','推合']
 sim=Rig('A')
 try:
  for case in cfg['cases']:
   tag=case['tag'];path=S/(tag+'.jsonl')
   rows=[]if not path.exists()else [json.loads(z)for z in path.read_text(encoding='utf8').splitlines()if z.strip()]
   for i in case['ids']:
    if i in [r['i']for r in rows]:continue
    sim.send(op='reset',index=i,pool='official',view=0,show=False)
    trace=[]
    for k in [0,1]:
     frames=sim.images()
     if tag=='D_camera':
      z=embed(net,pca,frames).mean(1)
      off=np.clip(.85*align_pos(z,ref)[0].cpu().numpy(),-.033,.033)
     elif tag=='D_fixed':off=np.zeros(2)
     else:raise ValueError(tag)
     q=dict(option=k,offset=off.tolist(),ratio=.21 if k==0 else 0.,aux=1 if k==0 else 2)
     r=sim.send(op='call',**q)
     trace.append(dict(q,**r,frame_sha=hashlib.sha256(frames.tobytes()).hexdigest(),shift=off.tolist()))
    result=sim.send(op='score')
    d=dict(i=i,key='control',view=0,adapt=False,mode=tag,steps=trace,result=result,program='移放[+0.21×推合];推合')
    with path.open('a',encoding='utf8')as f:f.write(json.dumps(d,ensure_ascii=False)+'\n')
    rows.append(d)
    print(tag,i,sum(a['result']['stable']for a in rows),len(rows),flush=True)
 finally:sim.close()
if __name__=='__main__':
 run(read(L/'plan/extras.json'))
 run_baselines()
