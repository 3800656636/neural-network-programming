from check import *
M=loadcsv('imitation')
def vals(k):return [r for r in M if r['method']==k]
def col(m,f):return np.array([float(r[f])for r in vals(m)]).reshape(6,11,10)
a=col('自动','before');b=col('自动','after');c=col('至多两步','after')
rng=np.random.default_rng(67);ix=rng.integers(0,11,(10000,11))
for x in [a-b,c-b]:
 gain=x.mean((0,2))[ix].mean(1)/a.mean((0,2))[ix].mean(1)
 print('grouped',np.quantile(gain,[.025,.975]),(x.mean((0,2))>0).sum(),'periods',x.mean((1,2))/a.mean((1,2)))
R=loadcsv('cases')
print('sustained gains',sum(min(float(r['val_pp']),float(r['main_pp']))>0 for r in R))
H=loadcsv('compound')
print('joint',sum(min(float(r[k+'_first']),float(r[k+'_second']))>0 for r in H for k in ['main']),sum(all(min(float(r[k+'_first']),float(r[k+'_second']))>0 for k in ['val','main','extra']) for r in H))
U=loadcsv('units')
print('stat repeat',sum(min(abs(float(r['dev'])),float(r['val'])*np.sign(float(r['dev'])),float(r['main'])*np.sign(float(r['dev'])))>=.2 for r in U))
print('corr with vol',sum(r['attribute']=='日波动'and min(abs(float(r['dev'])),float(r['val'])*np.sign(float(r['dev'])),float(r['main'])*np.sign(float(r['dev'])))>=.2 for r in U))
for i,n in enumerate(names):
 p=np.load(n+'_train.npz');pred=np.load(n+'_forecast.npz')
 seq=p['P'];groups=p['test'];sel=pred['record'].flatten()
 assert len(set(sel))==96 and set(sel).issubset(p['pool'])
 assert not {tuple(sorted(q))for q in seq[groups]}&{tuple(sorted(q))for q in seq[sel]}
 for r in loadcsv('controls'):
  if r['net']==n:assert r['unit']not in r['program'].split('/')
 t=np.load(n+'_truth.npz');assert np.array_equal(t['idx'],np.r_[p['known'],groups])
 assert np.isfinite(t['v']).all()and not np.isfinite(p['Y'][groups]).any()
 print(n,'temporal',round(1-b[i].mean()/a[i].mean(),4),'3v2',round((c[i]-b[i]).mean()/a[i].mean(),4))
print('passed')

