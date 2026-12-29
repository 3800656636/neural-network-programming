from stats36 import *
from frozen_numpy import dense
from zipfile import ZipFile,ZIP_DEFLATED
K=Path('kit30')
def verify(dest):
 total=probes=0
 for s in range(6201,6209):
  native=dense(f'raw/vcheck30_robust_{s}.npz')
  rows=json.loads((dest/str(s)/'queries.json').read_text('utf-8'))
  assert len(rows)==6*64
  for r in rows:
   i,=np.flatnonzero((native['panel']==r['panel'])&(native['method']==r['mode']))
   assert native['cost'][i]==r['steps']
   assert native['found'][i]==r['found']
   if r['found']==1:assert np.array_equal(native['code'][i],r['code'])
   assert np.array_equal(native['proof'][i,:r['steps'],:3],r['history'])
   total+=1;probes+=r['steps']
  play=json.loads((dest/str(s)/'metrics.json').read_text('utf-8'))
  assert play['purity']==1.
  for r in play['execution']:
   base,=[u for u in read('summary/L30_play_seed.csv')if int(u['seed'])==s and u['variant']==r['mode']]
   assert abs(float(base['worst'])-r['max_error'])<.00002
   assert round(float(base['whole'])*128)==r['programs']
   assert round(float(base['item'])*115200)==r['items']
 print('Per-probe and execution audit',total,probes,flush=True)
 return dict(methods=6,calibrations=total,probes=probes,program_variants=8,test_pairs=921600)
if __name__=='__main__':
 root=Path('../../../outputs/36项总验收')
 checks=verify(Path(sys.argv[1]if len(sys.argv)>1 else 'kitcheck'))
 name=root/'三十词复现包.zip'
 if len(sys.argv)==1:
  with ZipFile(name,'w',ZIP_DEFLATED,compresslevel=7)as z:
   for file in sorted(K.rglob('*')):
    if file.is_file()and file.suffix in ('.npz','.py','.md','.txt'):
     z.write(file,file.relative_to(K))
     print(file)
 with ZipFile(name)as z:assert z.testzip()is None
 print(name,name.stat().st_size)
 checks['zip_sha256']=hashlib.sha256(name.read_bytes()).hexdigest()
 Path('summary/kit_audit.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
