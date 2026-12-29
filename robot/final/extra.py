"""Renderer-only supplemental variations, never included in official Plus counts."""
import colorsys,hashlib,re,pathlib as p,xml.etree.ElementTree as ET,numpy as np
from registry import plus
def change(e,meta,tasks):
 m=e.m
 # Distinct surface, unchanged physical geometry, body mass, and contact mesh.
 key='moka_pot_1' if e.key=='pot'else 'akita_black_bowl_1'
 i=meta['material']
 rgb=colorsys.hsv_to_rgb((i*.61803398875)%1,.47+.15*(i%4),.42+.14*((i//4)%5))
 edited=[]
 for j in range(m.ngeom):
  if not (m.body(m.geom_bodyid[j]).name or '').startswith(key):continue
  if m.geom_group[j]!=1:continue
  m.geom_matid[j]=-1;m.geom_rgba[j,:3]=rgb;edited.append(int(j))
 assert len(edited)>0
 e.material=dict(geoms=edited,rgb=rgb)
 if meta['group']=='multi':
  txt=p.Path(tasks[meta['light']]['bddl']).read_text(encoding='utf8')
  name=re.search(r'(kitchen_light[\w]+)\)',txt)
  assert name,txt[:140]
  path=plus/'assets/scenes/lights'/(name[1]+'.xml')
  root=ET.parse(path);ls=root.findall('.//light')
  assert ls
  for spec in ls:
   idx=m.light(spec.attrib['name']).id
   for v in ('diffuse','specular','dir','pos','ambient','attenuation'):
    if v not in spec.attrib:continue
    val=np.fromstring(spec.attrib[v],sep=' ')
    if v=='dir':val=val/np.linalg.norm(val)
    getattr(m,'light_'+v)[idx]=val
   for v in ('directional','castshadow'):
    if v in spec.attrib:getattr(m,'light_'+v)[idx]=int(spec.attrib[v].lower()=='true')
  e.material.update(lights=len(ls),source=path.name)
def metadata(e):
 m=e.m;c=int(m.camera('agentview').id)
 return dict(camera=[*m.cam_pos[c].tolist(),*m.cam_quat[c].tolist()],light=m.light_diffuse.tolist(),directions=m.light_dir.tolist(),
  material=getattr(e,'material',None),obj_count=len(e.objs),assets=int(m.ntex))
