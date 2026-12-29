from field_arm import *
from field_score import data
import json,time
def main():
 a=Robot('panda_nohand');b=Robot('iiwa14')
 A=a.probes();B=b.probes();M=A@np.linalg.pinv(B)
 src=json.loads(Path('summary/Le_program.json').read_text())
 D=np.array(src['sensor_steps'])[1];R=np.array(src['rotation'])
 g,opt=data()
 raw=np.concatenate([np.load(path/f'task/controls_{k}.npy')for k in range(0,128,8)])
 conditions=['white_source_plain','checks_source_plain','checks_source_patch2','checks_source_template']
 opt.update({k:v.argmin(-1)for k,v in np.load(path/'task/object.npz').items()})
 conditions+=['white_plain_stable','checks_plain_original','checks_patch2_stable','checks_template_stable','checks_patch2_original','white_plain_original']
 actions=np.stack([opt[k]for k in conditions],-1)
 results=[];t=time.time()
 for i,s in enumerate(g['s']):
  qa=a.solve(xyz(s[:2]),a.neutral);qb=b.solve(xyz(s[:2]),b.neutral)
  memo={}
  def gen(arm,q,targets):
   qs=[]
   for p in targets:
    try:q=arm.solve(p,q)
    except RuntimeError as e:
     q=e.args[0][1];print('IK constrained',i,k,'A'if arm is a else 'B',np.linalg.norm(arm.fk(q)-p))
    qs.append(q)
   return np.array(qs+[q]*5)
  for k in np.unique(actions[i]):
   p=xyz(s[:2]+np.cumsum(D@(raw[i,k]@R),0))
   joint=gen(a,qa,p);other=gen(b,qb,p)
   programs=[joint,qb+(joint-qa),qb+(joint-qa)@M,other]
   rr=[];cc=[]
   for j,pr in enumerate(programs):
    arm=b if j else a
    tr,c=arm.program(qb if j else qa,s,pr,nstep=50)
    rr.append(tr);cc.append(c)
   memo[k]=dict(tr=rr,contacts=cc,p=p,joint=programs)
  results.append([[memo[k]for k in row]for row in actions[i]])
  if i%16==15:print(i+1,time.time()-t,flush=True)
 out={key:np.array([[[v[key]for v in row]for row in scene]for scene in results])for key in next(iter(memo.values()))}
 np.savez_compressed(path/'arm_raw.npz',**out,A=A,B=B,M=M,conditions=conditions,actions=actions)
if __name__=='__main__':main()



