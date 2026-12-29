"""Replay projected goals and record all control steps on both scene sets."""
from le_replay import *
def retrace(locked=True):
 if locked:
  folder=out/'locked';idx=np.load(folder/'decisions.npz')['ix']
 else:
  folder=out;idx=np.load('raw/le_stable.npz')['choices'][:,None]
 e=Record();rows=[];qs=[];actions=[];actual=0;hits=0
 for k in range(0,len(idx),8):
  ds=str(k) if locked else f'{k:03d}'
  obs=dict(np.load(folder/f'obs{ds}.npz'))
  g=dict(np.load(folder/(('end' if locked else 'grade')+ds+'.npz')))
  for j in range(8):
   raw=idx[k+j];seed,s=g['seed'][j],g['s'][j]
   used=np.unique(raw);traces=np.zeros((48,6,5))
   for v in used:
    state,im,_=playback(e,seed,s,obs['actions'][j,v])
    assert np.array_equal(state[-1],g['end'][j,v])
    assert np.array_equal(im,obs['rgb'][j,0])
    traces[v]=state[:,:5]
   rows.append(traces[raw]);actions.append(obs['actions'][j,raw,0])
   actual+=len(used)
   target=[]
   for z,cmd in enumerate(g['witness'][j]):
    assert not ((cmd[None]==obs['actions'][j]).all((1,2))).any()
    if locked:
     state,_,im=playback(e,seed,s,cmd)
     assert np.array_equal(im,obs['rgb'][j,1+z])
     assert np.array_equal(state[-1],g['y'][j,z])
     alt=state[-1].copy();alt[:2]=s[:2];alt[-2:]=0
     start(e,seed,alt)
     assert np.array_equal(e.render(),obs['rgb'][j,4+z])
     assert all(sh.point_query(tuple(s[:2])).distance>=15-1e-6 for sh in e.block.shapes)or np.max(abs(e._get_obs()[2:5]-alt[2:5]))<1.e-6
     hits+=int(any(sh.point_query(tuple(s[:2])).distance<15-1e-6 for sh in e.block.shapes))
    target.append(g['y'][j,z,:5])
   qs.append(target)
 tag='confirm'if locked else 'stable'
 np.savez_compressed('raw/le_trace_'+tag+'.npz',trajectory=np.array(rows),goal=np.array(qs),commands=np.array(actions),choices=idx)
 info=dict(locked=locked,physical_rollouts=actual,matches=idx.size,goal_overlap=hits if locked else None)
 print(info,flush=True)
 return info
if __name__=='__main__':
 audit=[retrace(),retrace(False)]
 Path('summary/Le_recheck.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
