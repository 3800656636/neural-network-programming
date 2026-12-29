"""Re-execute the selected commands from the original states. Outputs actual trajectory traces."""
from le_scene import *
import json,hashlib
def playback(e,seed,s,cmd):
 start(e,seed,s)
 before=e.render().copy()
 path=[e._get_obs()]
 for u in cmd:
  y,_=e.advance(np.array([-u[1],u[0]],float))
  path.append(y)
 return np.stack(path),before,e.render().copy()
def audit():
 e=Record()
 f=np.load('raw/le_choices.npz')
 acts=f['select']
 n,m,_=acts.shape
 records=[];distinct=0;tot=0;err=0.;qs=0;compat=[];cmds=[]
 for k in range(0,n,8):
  obs=dict(np.load(out/f'obs{k:03d}.npz'));g=dict(np.load(out/f'grade{k:03d}.npz'))
  for j in range(8):
   trial=k+j
   seed,s=g['seed'][j],g['s'][j]
   opts=obs['actions'][j];goals=g['witness'][j]
   raw=acts[trial]
   idx=np.unique(raw)
   saved=np.zeros((len(opts),6,7))
   for z in idx:
    track,start_im,last_im=playback(e,seed,s,opts[z]);y=g['end'][j,z]
    assert np.array_equal(start_im,obs['rgb'][j,0])
    err=max(err,float(np.abs(track[-1]-y).max()))
    assert np.array_equal(track[-1],y)
    saved[z]=track
   distinct+=len(idx);tot+=raw.size;records.append(saved[raw,:,:5]);cmds.append(opts[raw,0])
   for z,goal in enumerate(goals):
    assert not np.any((goal[None]==opts).all((1,2)))
    track,start_im,last_im=playback(e,seed,s,goal)
    assert np.array_equal(track[-1],g['y'][j,z])and np.array_equal(last_im,obs['rgb'][j,z+1])
    assert np.array_equal(start_im,obs['rgb'][j,0])
    qs+=1;compat.append(track[:,:5])
  if k%64==0:print(k,distinct,err,flush=True)
 audit=dict(scenes=n,unique_replays=distinct,graded_selections=tot,goals_separate=qs,maximum_endpoint_difference=err,
          decision_file_sha256=hashlib.sha256(Path('raw/le_choices.npz').read_bytes()).hexdigest())
 np.savez_compressed('raw/le_trace.npz',method=f['methods'],selected=np.array(records),cmds=np.array(cmds),goals=np.array(compat).reshape(n,3,6,5))
 Path('summary/Le_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
 print(audit,flush=True)
if __name__=='__main__':audit()
