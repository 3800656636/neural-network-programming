"""Execution-only plant. No mapping between arms, learning or changes to network inputs."""
from field_arm import *
from pathlib import Path
root=Path('semredo')
class Plant(Robot):
 def reset(self,q,s):
  m=self.m;d=self.d;mj.mj_resetData(m,d)
  d.qpos[:7]=q;d.ctrl[:]=q
  d.qpos[7:]=[*xyz(s[2:4])[:2],s[4]]
  mj.mj_forward(m,d)
  # Push-T may start in physical contact. Do not remove these scenes.
  if d.ncon:assert min(ct.dist for ct in d.contact)>-.002
def main():
 arms=[Plant(key)for key in ['panda_nohand','iiwa14']]
 for k in range(0,216,8):
  s=np.load(root/'judge'/f'y{k}.npz')['old']
  a=np.load(root/'input'/f'x{k}.npz')['a'][:,:,-3:,:]
  states=[];paths=[];res=[]
  for initial,actions in zip(s,a):
   models=[];residuals=[]
   for arm in arms:
    q=arm.solve(xyz(initial[:2]),arm.neutral)
    moves=[];errors=[]
    for cmd in actions:
     qs=[];prev=q;err=[]
     for p in xyz(initial[:2]+100*cmd.cumsum(0)):
      try:prev=arm.solve(p,prev)
      except RuntimeError as exc:prev=exc.args[0][1]
      err.append(1000*np.linalg.norm(arm.fk(prev)-p))
      qs.append(prev)
     tr,c=arm.program(q,initial,np.stack(qs),nstep=50)
     moves.append(tr);errors.append(err)
    models.append(moves);residuals.append(errors)
   paths.append(models);res.append(residuals)
  tr=np.array(paths);u=tr[...,-1,:]
  y=np.zeros((*u.shape[:-1],7))
  y[...,:2]=(u[...,:2]-center[:2])*1000+256
  y[...,2:4]=(u[...,3:5]-center[:2])*1000+256;y[...,4]=u[...,5]
  np.savez_compressed(root/'judge'/f'arms{k}.npz',end=y,trace=tr,ikerror=res)
  print(k,round(float(np.max(res)),4),flush=True)
if __name__=='__main__':main()
