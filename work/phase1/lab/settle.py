"""Offline development diagnostics. Primitive: placing only. No combination trajectories or actions.
Pose measurements written here are post hoc diagnostics. Never exposed to acting process.
"""
from motor import *
from arena import *
from eval_truth import REGION,BOWL
def measure(e):
 d=e.sim.data
 b=d.get_body_xpos(BOWL).copy();z=d.get_body_xmat(BOWL).reshape(3,3)[2,2];site=d.get_site_xpos(REGION)
 return dict(delta=(b-site).tolist(),height=float(b[2]),cos=float(z),drawer=float(-d.get_joint_qpos('white_cabinet_1_bottom_level')),placed=bool(e.score()[0]))
def tune(study,config,n=5):
 e=Arena('bowl');p=read(M/'templates_A.json')[0];sh=np.load(L/'record/guide_dev_A.npz')['plain'][:5,0]*.85
 results=[]
 try:
  for j,g in enumerate(config):
   for i in range(n):
    e.reset(i,'dev')
    for r in range(10):e.step(np.array([0.,0.,0.,0.,0.,0.,-1.]))
    init=measure(e)
    trial=execute(e.obs,e.step,p,sh[i],g)
    end=measure(e)
    print(j,i,end['placed'],np.round(end['delta'],3),np.round([init['height'],end['height'],end['cos'],end['drawer']],3),flush=True)
    results.append(dict(group=j,i=i,case=g,init=init,end=end,aperture=trial['width']))
    (L/'record'/f'{study}.json').write_text(json.dumps(results))
 finally:e.close()
if __name__=='__main__':
 tune('settle1',[{},dict(drop=[0,.022,0]),dict(drop=[0,.036,-.015]),dict(drop=[0,.016,.035]),dict(drop=[0,.006,-.02])],n=3)

