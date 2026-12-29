from registry import *
import re
from collections import Counter
base=plus/'assets'
def audit():
 cls=(plus/'envs/problems/libero_kitchen_tabletop_manipulation.py').read_text(encoding='utf8')
 classmap={}
 for g,b in re.findall(r'class (\w+)\(.*?\):(.*?)(?=\nclass |\Z)',cls,re.S):
  m=re.search(r'"scene_xml": "([^"]+)"',b)
  if m:classmap[g.lower()]=m[1]
 missing=set();done=set()
 def check(f):
  if f in done:return
  done.add(f)
  if not f.exists():missing.add(f.as_posix());return
  for k in re.findall('file="([^"]+)"',f.read_text(encoding='utf-8')):
   if not (f.parent/k).exists():missing.add((f.parent/k).as_posix())
 for r in read(P/'plus.json'):
  q=Path(r['bddl']);y=q.read_text(encoding='utf8');name=y.split('problem ')[1].split(')')[0].lower()
  if name not in classmap:missing.add(name);continue
  check(base/classmap[name])
 for q in (base/'new_objects').rglob('*.xml'):check(q)
 print('checked',len(done),'missing',len(missing),sorted(missing)[:3])
 save(R/'asset_audit.json',dict(files=len(done),missing=sorted(missing)))
if __name__=='__main__':audit()
