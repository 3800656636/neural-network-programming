"""Selection by BDDL metadata alone, before running any policy on the challenge."""
from pathlib import Path
import json,hashlib,re
D=Path('final/data');R=Path('final/record');P=Path('final/plan');M=Path('final/model')
native=Path('LIBERO-master/libero/libero');plus=Path('final/lp/libero/libero')
def save(f,x):f.write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def sha(f):
 with open(f,'rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def task(root,key):
 names={'stove':'KITCHEN_SCENE3_turn_on_the_stove','pot':'KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it','cup':'KITCHEN_SCENE3_put_the_moka_pot_on_the_stove','pan':'KITCHEN_SCENE3_put_the_frying_pan_on_the_stove','fry':'KITCHEN_SCENE3_turn_on_the_stove_and_put_the_frying_pan_on_it','k4':'KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it','bowl':'KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet','close':'KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet'}
 return root/'bddl_files'/('libero_10'if key in ('pot','k4')else 'libero_90')/(names[key]+'.bddl')
def listing():
 src=read(plus/'benchmark/task_classification.json')['libero_10'];lis=[]
 for r in src:
  n=r['name'];c=r['category'];difficulty=r['difficulty_level']
  if not n.startswith(('KITCHEN_SCENE3_','KITCHEN_SCENE4_')):continue
  if c not in ('Background Textures','Camera Viewpoints','Light Conditions','Objects Layout'):continue
  key='pot'if n.startswith('KITCHEN_SCENE3_')else 'k4'
  b=task(plus,key).stem
  assert n.startswith(b)
  typ='add'if '_add_' in n else 'layout'if '_level' in n else 'view' if '_view_'in n else 'light'if '_light_'in n else 'background'
  bf=plus/'bddl_files/libero_10'/((b if typ=='view'else n)+'.bddl')
  sf=plus/'init_files'/('libero_newobj'if typ in ['add','layout']else '')/'libero_10'/((n if typ in ['add','layout']else b)+'.pruned_init')
  item=dict(id=r['id'],task=key,group=typ,difficulty=difficulty,name=n,source=str(sf.as_posix()),bddl=str(bf.as_posix()))
  assert bf.exists()and sf.exists(),item
  item.update(bddl_sha=sha(bf),init_sha=sha(sf));lis.append(item)
 return lis
def ext(L):
 # Construct new target material and new combinations strictly apart from official tasks.
 import random
 a=[]
 for task in ['pot','k4']:
  rng=random.Random(378 if task=='pot'else 379)
  fields={}
  for k in ['view','background','light','add']:
   v=[r['id']for r in L if r['task']==task and r['group']==k];rng.shuffle(v);fields[k]=v
  for i in range(40):
   a.append(dict(id=10000+len(a),task=task,group='appearance',init=i,material=i))
   a.append(dict(id=10000+len(a),task=task,group='multi',init=i,material=(i+13)%40,**{k:v[i%len(v)]for k,v in fields.items()if k!='add'}))
 return a
if __name__=='__main__':
 import collections
 ls=listing();print(len(ls),collections.Counter((r['task'],r['group'])for r in ls))
 assert len(ls)==313 and len(set(t['id']for t in ls))==313
 save(P/'plus.json',ls);save(P/'supplement.json',ext(ls))
 print(sha(P/'protocol.md'),sha(P/'plus.json'),sha(P/'supplement.json'))
