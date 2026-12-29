"""Post-hoc physical accounting for the locked choices; no learned parameter or new scene."""
from le_score import *
def explain():
 d=np.load('raw/le_trace_confirm.npz')
 rows=[];detail=[]
 for mode,offset in [('full',0),('return',3)]:
  tasks=[x for x in read('summary/Le_confirm_detail.csv')if x['goal']==mode and float(x['motion'])>=5]
  s=np.array([int(x['scene'])for x in tasks]);j=np.array([int(x['task'])+offset for x in tasks])
  err=np.array([[float(x['default']),float(x['stable'])]for x in tasks])
  tr=d['trajectory'][s,:,j];goal=d['goal'][s,j-offset]
  m=dist(points(tr[:,:,-1]),points(tr[:,:,0]))
  cmd=d['commands'][s,:,j]
  speed=np.linalg.norm(cmd,axis=-1);mag=abs(np.diff(speed,axis=1)[:,0])>1.e-5
  rot=np.linalg.norm(np.diff(cmd/speed[...,None],axis=1),axis=-1)[:,0]>1.e-5
  prior=err[:,0]<=10;after=err[:,1]<=10
  assert np.array_equal(mag|rot,d['choices'][s,0,j]!=d['choices'][s,1,j])
  for a,b,name in [(0,0,'same'),(1,0,'magnitude'),(0,1,'heading'),(1,1,'both'),(-1,-1,'all')]:
   ix=(mag==a)&(rot==b)if a>=0 else mag|~mag
   rows.append(dict(goal=mode,change=name,n=int(ix.sum()),hit_before=int((prior&ix).sum()),hit_after=int((after&ix).sum()),rescued=int((~prior&after&ix).sum()),lost=int((prior&~after&ix).sum()),moved_before=int((m[ix,0]>1.e-6).sum()),moved_after=int((m[ix,1]>1.e-6).sum()),mean_reduction_contribution=float((err[ix,0]-err[ix,1]).sum()/len(err))))
  for idx in range(len(tasks)):
   for h,name in enumerate(['original','weighted']):
    y=tr[idx,h];r=dist(points(y),points(goal[idx]))
    assert np.isclose(r[-1],err[idx,h])
    detail.append(dict(goal=mode,display_id=idx+1,scene=int(s[idx]+1),target=int(j[idx]-offset+1),rule=name,
      movement=m[idx,h],arm_travel=np.linalg.norm(y[-1,:2]-y[0,:2]),cmd_x=cmd[idx,h,0],cmd_y=cmd[idx,h,1],
      **{'error_step_'+str(l):v for l,v in enumerate(r)}))
 write('summary/Le_switch.csv',rows);write('summary/Le_paths.csv',detail)
if __name__=='__main__':explain()
