"""Post hoc only. Do not use these labels to train models, cluster, or choose graph correspondence."""
from pathlib import Path
import json, xml.etree.ElementTree as ET
import h5py
import numpy as np
from robot import environment, here
from robosuite.utils.camera_utils import get_camera_transform_matrix

BOWL="akita_black_bowl_1_main"
DRAWER="white_cabinet_1_cabinet_bottom"
REGION="white_cabinet_1_bottom_region"
OUT=here/"runs"
FIELDS={
 "index":"[episode, j] in original episode order. Observation t=9+4*j. Reconstruct MuJoCo state states[t+1].",
 "grip_width":"Finger joint 1 minus joint 2 in m, aperture proxy",
 "drawer_open_m":"Negative bottom_level prismatic coordinate in m, small negative values near closed possible",
 "ee_bowl_dist":"Euclidean distance from grip site to bowl body center in m",
 "ee_drawer_dist":"Euclidean distance from grip site to drawer bottom region site in m",
 "bowl_drawer_dist":"Euclidean distance from bowl body center to drawer bottom region site in m",
 "drawer_closing_speed":"Decrease in drawer opening over prior 4 steps, m/s",
 "ee_bowl_approach_speed":"Decrease in grip to bowl distance over prior 4 steps, m/s",
 "ee_drawer_approach_speed":"Decrease in grip to drawer distance over prior 4 steps, m/s",
 "grip_closing_speed":"Decrease in finger aperture over prior 4 steps, m/s",
 "bowl_inside":"LIBERO In predicate for black bowl and bottom drawer",
 "drawer_closed":"LIBERO Close predicate for bottom drawer",
 "drawer_open":"LIBERO Open predicate for bottom drawer",
 "ee_bowl_contact":"MuJoCo contact between any gripper geom and black bowl",
 "ee_drawer_contact":"MuJoCo contact between any gripper geom and bottom drawer including handle",
 "bowl_drawer_contact":"MuJoCo contact between black bowl and bottom drawer",
 "bowl_lifted":"Proxy, bowl body center more than 3 cm above starting height, can include bowl in drawer",
 "bowl_held":"Proxy, both fingers touch bowl and bowl is raised over 3 cm",
 "both_fingers":"MuJoCo contacts between both sets of finger geoms and bowl",
}
for key,name in [('ee','grip site'),('bowl','black bowl center'),('drawer','bottom region site'),('bottle','wine bottle center')]:
 for axis in 'xyz':FIELDS[key+'_'+axis]=f"{name} world {axis} in m"
 for key2 in ('row','col'):FIELDS[key+'_'+key2]=f"{name} projected agentview {key2} in 12x12 grid, top left corner at (0,0), first cell center (0.5,0.5), no clipping or visibility test"
 if key in ('ee','bowl'):
  FIELDS[key+'_speed']=f"{name} net displacement norm over prior 4 steps divided by elapsed seconds in m/s"
  for axis in 'xyz':FIELDS[key+'_v'+axis]=f"{name} net displacement {axis} over prior 4 steps divided by elapsed seconds in m/s"

def reset_fixtures(sim,d):
 xml=ET.fromstring(d.attrs['model_file'])
 for name in ('white_cabinet_1_main','wine_rack_1_main'):
  body=xml.find(f".//worldbody/body[@name='{name}']")
  i=sim.model.body_name2id(name)
  sim.model.body_pos[i]=np.fromstring(body.attrib['pos'],sep=' ')
  sim.model.body_quat[i]=np.fromstring(body.get('quat','1 0 0 0'),sep=' ')
 camera=xml.find(".//camera[@name='agentview']")
 cam_idx=sim.model.camera_name2id('agentview')
 assert np.allclose(sim.model.cam_pos[cam_idx],np.fromstring(camera.attrib['pos'],sep=' '),atol=1e-5)
 assert np.allclose(sim.model.cam_quat[cam_idx],np.fromstring(camera.attrib['quat'],sep=' '),atol=1e-5)

def read(e,state):
 sim=e.env.sim; m=sim.model; d=sim.data
 e.set_state(state);sim.forward()
 p={'ee':d.get_site_xpos('gripper0_grip_site').copy(),'bowl':d.get_body_xpos(BOWL).copy(),'drawer':d.get_site_xpos(REGION).copy(),'bottle':d.get_body_xpos('wine_bottle_1_main').copy()}
 v=dict(grip_width=float(state[8]-state[9]),drawer_open_m=-float(d.get_joint_qpos('white_cabinet_1_bottom_level')))
 for a,b in [('ee','bowl'),('ee','drawer'),('bowl','drawer')]:
  v[a+'_'+b+'_dist']=np.linalg.norm(p[a]-p[b])
 return v,p

def inspect(e,tags,projection,p,v,initial_z):
 sim=e.env.sim
 for key,pos in p.items():
  for axis,val in zip('xyz',pos):v[key+'_'+axis]=float(val)
  u=projection@np.r_[pos,1.]
  assert u[2]>0
  v[key+'_row']=u[1]/u[2];v[key+'_col']=u[0]/u[2]
 for k in ('ee_bowl_contact','ee_drawer_contact','bowl_drawer_contact'):v[k]=False
 fingers=set()
 for c in sim.data.contact[:sim.data.ncon]:
  a,b=tags[c.geom1],tags[c.geom2]
  if a>b:a,b=b,a
  if a==1 and b==2:v['bowl_drawer_contact']=True
  if a==1 and b in (3,4,5):
   v['ee_bowl_contact']=True
   if b in (4,5):fingers.add(b)
  if a==2 and b in (3,4,5):v['ee_drawer_contact']=True
 v['both_fingers']=len(fingers)==2
 v['bowl_lifted']=v['bowl_z']>initial_z+.03
 v['bowl_held']=v['both_fingers'] and v['bowl_lifted']
 pred=e.env._eval_predicate
 v['bowl_inside']=bool(pred(['in','akita_black_bowl_1',REGION]))
 v['drawer_closed']=bool(pred(['close',REGION]))
 v['drawer_open']=bool(pred(['open',REGION]))

def extract(task):
 e=environment(task)
 rows=[];index=[]
 try:
  sim=e.env.sim
  tags=[]
  for i,bid in enumerate(sim.model.geom_bodyid):
   body=sim.model._model.body(bid).name;geom=sim.model._model.geom(i).name or ''
   tag=0
   if body==BOWL:tag=1
   if body==DRAWER:tag=2
   if body.startswith('gripper0_'):
    tag=4 if 'finger1' in geom else 5 if 'finger2' in geom else 3
   tags.append(tag)
  assert set(tags)==set(range(6))
  check={'max_abs_joint_err':0.,'max_abs_gripper_err':0.,'max_abs_ee_err_m':0.,'mean_abs_ee_err_m':0.}
  with h5py.File(here/'data'/(task+'.hdf5'))as f:
   for i in range(50):
    d=f['data/demo_'+str(i)]
    reset_fixtures(sim,d)
    s=d['states'][:];obs=d['obs'];ee=obs['ee_pos'][:]
    jt=np.abs(obs['joint_states'][:-1]-s[1:,1:8]).max()
    gt=np.abs(obs['gripper_states'][:-1]-s[1:,8:10]).max()
    check['max_abs_joint_err']=max(check['max_abs_joint_err'],float(jt))
    check['max_abs_gripper_err']=max(check['max_abs_gripper_err'],float(gt))
    assert jt<1e-8 and gt<1e-8
    vprev,pprev=read(e,s[6])
    projection=get_camera_transform_matrix(sim,'agentview',12,12)
    assert np.allclose(pprev['bowl'],s[6,10:13])
    for j,t in enumerate(range(9,len(s)-4,4)):
     v,p=read(e,s[t+1])
     err=np.abs(ee[t]-p['ee'])
     check['max_abs_ee_err_m']=max(check['max_abs_ee_err_m'],float(err.max()))
     check['mean_abs_ee_err_m']+=float(err.mean())
     dt=s[t+1,0]-s[t-3,0]
     assert np.isclose(dt,.2)
     for key in ('ee','bowl'):
      vel=(p[key]-pprev[key])/dt
      for axis,val in zip('xyz',vel):v[key+'_v'+axis]=float(val)
      v[key+'_speed']=np.linalg.norm(vel)
     for quantity,speed in [('ee_bowl_dist','ee_bowl_approach_speed'),('ee_drawer_dist','ee_drawer_approach_speed'),('drawer_open_m','drawer_closing_speed'),('grip_width','grip_closing_speed')]:
      v[speed]=(vprev[quantity]-v[quantity])/dt
     inspect(e,tags,projection,p,v,s[0,12])
     rows.append(v);index.append((i,j))
     pprev=p;vprev=v
 finally:e.close()
 check['mean_abs_ee_err_m']/=len(rows)
 print(task,len(rows),check,flush=True)
 assert check['max_abs_ee_err_m']<.01 and check['mean_abs_ee_err_m']<.001
 assert set(rows[0])==set(FIELDS)-{'index'}
 out={k:np.asarray([v[k]for v in rows])for k in rows[0]}
 assert all(np.isfinite(a).all() for a in out.values())
 check['positives']={k:int(a.sum()) for k,a in out.items() if a.dtype==bool}
 print(check['positives'],flush=True)
 np.savez_compressed(OUT/('truth_'+task+'.npz'),index=np.asarray(index,dtype=np.int32),**out)
 check['windows']=len(rows)
 return check

if __name__=='__main__':
 report={}
 for task in ['bowl','close','combo']:
  report[task]=extract(task)
  (OUT/'truth_fields.json').write_text(json.dumps(dict(fields=FIELDS,checks=report,usage='Post hoc evaluation only. Never for fitting, clustering, or discovering word correspondences. Contacts are reconstructed point samples. Camera coordinates are projected centers, not pixel labels.'),indent=2),encoding='utf-8')

