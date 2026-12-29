from teach import *
from check import loadcsv
tab=loadcsv('imitation');ref,x=getexamples()
blocks={}
for n in names:
 t=Teach(n);b=t.read(x);r=t.read(ref)
 bytype={m:[v for v in tab if v['net']==n and v['method']==m] for m in ['自动','至多两步','单步','三步','二阶推算']}
 pack={}
 for m,obs in bytype.items():
  Q=np.array([[int(a)for a in row['program'].split('/')]for row in obs])
  out,bp=t.apply(x,Q)
  assert np.allclose(np.linalg.norm(out-r,axis=1),[float(z['after']) for z in obs],atol=2e-6)
  pack[m]=[[int(z['length']),float(z['after']),np.round(v.astype(float),6).tolist()] for z,v in zip(obs,out)]
 blocks[n]=dict(before=[float(i['before'])for i in bytype['自动']],r=np.round(r.astype(float),6).tolist(),b=np.round(b.astype(float),6).tolist(),data=pack)
meta=dict(blocks=blocks,ref=ref.round(2).astype(float).round(2).tolist(),x=x.round(2).astype(float).round(2).tolist(),dates=D['extradays'].astype(int).tolist())
Path('viewer.html').write_text(Path('view.html').read_text(encoding='utf-8-sig').replace('DATAHERE',json.dumps(meta,ensure_ascii=False,separators=(',',':'))),encoding='utf8')
