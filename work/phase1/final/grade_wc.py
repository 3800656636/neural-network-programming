from score_w import *
def run():
 for part in ('w_method','wc_method','w_prediction','wc_prediction','w_blind'):
  for p,v in read(P/f'lock_{part}.json').items():assert sha(Path(p))==v,p
 r=list(csv.DictReader((P/'wrist_blind.tsv').open(encoding='utf-8-sig'),delimiter='\t'))
 d=read(R/'wc_output.json');w=read(R/'wrist_test_output.json')
 assert [int(i['num'])for i in r]==list(range(200))
 ok=np.asarray([i['held']!='?'for i in r]);y=np.asarray([i['held']=='1'for i in r])[ok]
 scores=np.array(d['values']);v=scores[ok]
 out=dict(score=cls(y,v,interval=True),other=diff(y,v,np.asarray(w['outputs']['auto_gate'])[ok]),comparisons={},readout=read(R/'wc_fit.json'))
 tests=d['tests']
 for tag,more in tests.items():
  if not isinstance(more,dict):continue
  q=np.asarray(more['score']);z=q[ok]
  f=np.asarray(more['forecast'])-tests['base_error'];l=np.asarray(more['local'])-tests['base_site']
  out['comparisons'][tag]=dict(conditional=cls(y,z),known=int(sum((v>0)!=(z>0))),flip_total=int(sum((q>0)!=(scores>0))),
   diff=diff(y,v,z),forecast_delta=float(f.mean()),forecast_ci=ci(f),site_delta=float(l.mean()),site_ci=ci(l))
 print('site',out['readout']['rule'],'valid',out['score'])
 print({k:(v['known'],v['conditional']['correct'])for k,v in out['comparisons'].items()})
 save(R/'wc_summary.json',out)
if __name__=='__main__':run()
