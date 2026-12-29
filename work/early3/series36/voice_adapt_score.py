from voice_score import *
def run():
 ready=Path('raw/voiceATranscript_5.npz').is_file()
 coh=[];un=[];scores=[];traces={}
 for i in range(6):
  y=np.load(f'data/voiceGrader_{i}.npz')['V']
  a=dict(np.load(f'raw/voiceAPred_{i}.npz'));C=dict(np.load(f'raw/voiceACal_{i}.npz'))
  for k,q in C.items():coh.append(dict(fold=i,mode=k,quality=(q==y[:80]).mean()))
  ix=a.pop('pairs')
  d=np.load('data/voiceATruth.npz');g,t=d['g'],d['T']
  def route(v):
   n=np.arange(128)[:,None]
   return t[n,g[n,v[ix[:,0]]],v[ix[:,1]]]
  actual=route(y[80:])
  for j,q in a.items():
   if j.startswith('winner_'):continue
   ok=route(q)==actual;known=q==y[80:]
   source=j.split('_')[0];base=a[source+'_base']
   un.append(dict(fold=i,method=j,read=known.mean(),program=ok.mean(),gain=known.mean()-(base==y[80:]).mean(),programGain=ok.mean()-(route(base)==actual).mean()))
   traces.setdefault('id_'+j,[]).append(ok.mean(1))
  if ready:
   read=dict(np.load(f'raw/voiceATranscript_{i}.npz'))
   for k,v in read.items():
    mask=(a['self_'+k]==y[80:])[ix].all(1)
    ok=v==actual
    scores.append(dict(fold=i,condition=k,hit=ok.mean(),both=mask.mean(),conditional=ok[mask].mean(),intent=(v==route(a['self_'+k])).mean(),gain=ok.mean()-(read['base']==actual).mean(),first=(v==a['winner_'+k]).mean()))
    traces.setdefault('write_'+k,[]).append(ok.mean(1))
 summary('adapt',un,['method']);summary('learn',coh,['mode'])
 if ready:
  summary('spoken',scores,['condition'])
  dx=[]
  for a,b in [('write_both80','write_base'),('id_self_both80','id_self_base'),('id_self_both80','id_self_shuffled80'),('id_self_both80','id_raw_both80'),('id_raw_both80','id_raw_base'),('id_self_both80','id_random_both80')]:
   d=np.array(traces[a])-np.array(traces[b])
   dx.append(dict(method=a,versus=b,**interval(twoway(d),'change'),wins=(d.mean(1)>0).sum()))
  write('summary/V_adapt_delta.csv',dx)
if __name__=='__main__':run()
