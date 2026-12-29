from asset_subset import *
import posixpath
from collections import Counter
native=p.Path('LIBERO-master/libero/libero/assets')
def select():
 names={'scenes/textures/gray_ceramic_tile.png','scenes/textures/yellow_linen.png'}
 for i in (base/'envs/arenas/style.py').read_text(encoding='utf8').splitlines():
  if 'yellow-linen' in i or 'gray-ceramic' in i:
   for n in re.findall(r'[\w.-]+\.png',i):names.add('scenes/textures/'+n)
 for f in (sub/'scenes').rglob('*.xml'):
  rel=f.relative_to(sub).as_posix()
  if not 'kitchen'in rel or rel.startswith(('scenes/kitchenxml','scenes/light/')):continue
  for k in re.findall('file="([^"]+)"',f.read_text(encoding='utf-8')):
   names.add(posixpath.normpath(posixpath.join(posixpath.dirname(rel),k)))
 print('deps',len(names))
 for v in entries():
  n,o,c,s,crc=v
  if n not in names and not (n.startswith('textures/')and s<2000000 or n.startswith('stable_hope_objects/')):continue
  old=native/n;target=sub/n
  if not target.exists()and old.exists()and old.stat().st_size==s and zlib.crc32(old.read_bytes())==crc:
   import shutil
   target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(old,target)
  yield v
if __name__=='__main__':extract(list(select()))
