"""Presentation of recorded simulation frames without interpolating or replacing any frames."""
from pathlib import Path
import numpy as np,json,sys,io,base64
from PIL import Image
S=Path('lab/trials')
def frame(im,quality=86):
 fp=io.BytesIO();Image.fromarray(im).save(fp,format='JPEG',quality=quality,optimize=True)
 return 'data:image/jpeg;base64,'+base64.b64encode(fp.getvalue()).decode('ascii')
def snapshot(tag,idx,short=True):
 rec=next(y for y in [json.loads(s)for s in (S/(tag+'.jsonl')).read_text(encoding='utf8').splitlines()]if y['i']==idx)
 t=10;ts=[t]
 for r in rec['steps']:
  n=r['length']-10
  ts.extend([k for k in range(t+1,t+1+n)if not k%14])
  t+=n+10;ts.append(t)
 img=np.load(S/tag/f'{idx}.npz')['images']
 assert ts[-1]==rec['result']['frames'] and len(ts)==len(img),(idx,ts,len(img))
 ids=[int(abs(np.array(ts)-j).argmin())for j in [10,84,126,182,224,252,350,ts[-1]]]if short else range(len(ts))
 end=rec['result']
 return dict(frames=[frame(img[j],81 if short else 90)for j in ids],steps=[ts[j]for j in ids],status='成功'if end['stable']else ('未关严' if end['last'][0]else '未入屉'),hash=rec['steps'][0]['frame_sha'],details=end)
def inline(dest):
 data={i:[snapshot(t,i)for t in ('M_cut','M_A','M_B')]for i in [50,53,58,59]}
 for i,v in data.items():
  assert len({f['hash']for f in v})==1
  print(i,[f['status']for f in v],v[1]['steps'])
 template=Path('lab/world-replay.fragment.html').read_text(encoding='utf-8-sig')
 code=template.replace('__REPLAY_DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')))
 assert len(code.encode())<1000000
 dest.write_text(code,encoding='utf-8')
 print(dest.stat().st_size)
if __name__=='__main__':inline(Path(sys.argv[1]))
