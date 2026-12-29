from asset_subset import *
import shutil
names=[p.Path(x).relative_to(sub).as_posix() for x in json.loads(p.Path('final/record/asset_audit.json').read_text())['missing']]
for n,o,c,s,crc in entries():
 if n in names:
  for k in ['kitchen250','lights']:
   alt=sub/n.replace('kitchenxml',k)
   if alt.exists() and zlib.crc32(alt.read_bytes())==crc and alt.stat().st_size==s:
    target=sub/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(alt,target);print(n,'crc',crc);break
extract([x for x in entries() if x[0]in names])
