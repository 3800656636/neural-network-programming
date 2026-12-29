from basket_files import *
from lock_d2 import seal
from itertools import permutations
import re
WPLAN=['汤罐','奶酪盒','番茄酱罐','番茄酱瓶']
def jobs():
 jobs=[]
 def add(part,key,index,seq,mode,record=False):
  words=[WPLAN[i]for i in seq]
  jobs.append(dict(id=part+'_'+str(index)+'_'+''.join(map(str,seq))+'_'+mode,stage=part,key=key,index=index,
                   tokens=words,requested=list(seq),mode=mode,video=record))
 for i in range(45,50):
  for j,k in enumerate(BK):add('single',k,i,[j],'write',i==45)
 for i in range(50):
  for mode in ('write','wrong','off','direct'):add('pair','pair',i,[0,1],mode,i in [0,7,19,31,42]and mode in ('write','wrong'))
 for i in range(96600,96610):
  for p in permutations(range(4),2):add('order','pair',i,p,'write',i==96600)
 assert len(jobs)==len(set(j['id']for j in jobs))==340
 return jobs
def locked():
 records=jobs()
 path=P/'basket_plan.json'
 if path.exists():assert read(path)==records
 else:save(path,records)
 for k,v in read(P/'lock_main.json').items():assert sha(Path(k))==v,k
 assert metadata()==read(P/'basket_sources.json')
 files=[Path('final')/(k+'.py')for k in ['basket_files','basket_data','basket_code','basket_env','basket_plan','basket_policy','basket_refine','basket_live','basket_grade','execute3','wordflow','world','arm','initset']]
 files.extend([P/'basket.md',P/'basket_exec.md',P/'lock_main.json',P/'basket_plan.json',P/'basket_sources.json',R/'basket_split.json',
     M/'basket_templates.json',M/'basket_params.json',M/'basket_writer.pt',M/'basket_guide.pt',M/'basket_bounded.pt',BD/'pair_official.npy'])
 files+=list(BD.glob('*_motor.npz'))
 files+=list(BD.glob('*_approach.npz'))
 files+=list(BD.glob('*_image.npz'))
 seal('basket',files)
 return sha(P/'lock_basket.json')
if __name__=='__main__':
 print(len(jobs()))
 if 'lock'in sys.argv:locked()
