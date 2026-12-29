"""Post-lock negative controls on the finite vocabulary. None of these analyses train the compiler."""
from align import *
import itertools
def main():
 R=Path('lab/record');report={}
 truth=[row.split(',')for row in (R/'scorer_only.csv').read_text().splitlines()]
 for key in 'AB':
  h=read(M/f'align_{key}.json')
  x=np.array(h['nodes'])
  # Compare one full matching to every possible 1-1 map. Word permutations preserve topology.
  cost,map0=evaluate_graph(x)
  assert list(map0)==[WORDS.index(i)for i in h['proposals']]
  modes=h['fit']['mode'];labels=np.array(h['fit']['ids'])
  match=[]
  for perm in itertools.permutations(range(4)):
   nodes=np.stack([asgraph(sequence(np.array(m))[list(perm)])for m in modes])
   c,t=evaluate_graph(np.stack([nodes[labels==j].mean(0)for j in range(2)]))
   match.append(dict(order=list(perm),roles=[WORDS[o]for o in t],recovered=int((t==map0).sum())))
  # Simpler controls. Direct actuator state alone and plain duration with a 1-D nearest-center rule.
  xtrain=[];xtest=[];gates=[];ytrain=[];ytest=[]
  for s,i,t,k in truth:
   if s not in ['fit','audit']:continue
   a=np.load(f'lab/source/blind/{s}{i}.npz')['a'][2:,:,-1].mean(1)>0
   x=[len(a),a.mean(),int(a.any())]
   if s=='fit':
    xtrain.append(x);ytrain.append(int(t=='bowl'));gates.append(a)
   else:xtest.append(x);ytest.append(int(t=='bowl'))
  def classify(q):
   centers=np.array([np.mean([v[q]for v,z in zip(xtrain,ytrain)if z==a])for a in (0,1)])
   y=np.argmin(abs(np.array(xtest)[:,q,None]-centers),1)
   return int((y==np.array(ytest)).sum())
  guess=np.array([i[2] for i in xtest]);names=read(R/'names.json')[key]['audit']
  report[key]=dict(roles=h['proposals'],phase=h['phase'],bootstrap=h['bootstrap'],labels_permutation_exact=1/42,temporal_permutation_exact=sum(t['recovered']==2 for t in match),permutations=match,
       duration_only=classify(0),actuator_any=int((guess==ytest).sum()),actuator_nearest=classify(1),audit=names)
  print(key,h['proposals'],sum(t['recovered']==2 for t in match),'of',len(match),match[-1],classify(0),classify(1),int((guess==ytest).sum()))
 dump(R/'lexical_audit.json',report)
if __name__=='__main__':main()
