# Pure compilation. Does not use true transformation tables or physical direction definitions.
from stats36 import *
from wordset import direct,speeds,aliases,opwords
from scipy.optimize import linear_sum_assignment
from itertools import permutations
def lexicon(keys):
 words=[t+'向'+d for t in speeds for d in direct]
 return np.array([np.where(keys==w)[0].item()for w in words])
def routes():
 return [q for q in ['answers','chat','q3','direct','long']if Path(f'raw/H_teacher_{q}.npz').exists()]
def original(teacher):
 f=np.load(f'raw/H_teacher_{teacher}.npz')
 return np.array([[[f[f'op_{i}_{j}_{m}']for m in range(4)]for j in range(3)]for i in range(6)])
def fitmat(x,assign=False):
 # rows of real-valued predictions; constrained and independent variants kept separate
 if not assign:return np.asarray(x).argmax(1)
 return linear_sum_assignment(-np.asarray(x))[1]
def token_maps():
 n=6;r=np.random.default_rng(2429203)
 a=np.load('data/cnvectors.npz');q=a['x']/np.linalg.norm(a['x'],axis=1,keepdims=True);vec=dict(zip(a['keys'],q))
 for j,lex in enumerate(aliases):
  data={}
  for k in routes():
   if k in ('direct','long'):continue
   bank=np.load(f'raw/H_teacher_{k}.npz')
   data[k]=[np.stack([bank['term__'+w]for w in part]) for part in (lex[:4],lex[4:])]
  pair=list(zip([lex[:4],lex[4:]],[direct,speeds]))
  data['character']=[np.array([[float(mark in token)for mark in letters]for token in part])for part,letters in pair]
  data['random']=[r.normal(size=(len(t),len(t)))for t,_ in pair]
  if all(w in vec for w in lex):
   data['w2v']=[np.array([[vec[term]@vec[canonical] for canonical in ref]for term in a])for a,ref in zip([lex[:4],lex[4:]],[aliases[0][:4],aliases[0][4:]])]
  for k,(a,b) in data.items():
   # Shuffle both rows and candidate labels before resolving ties. Absolute row order must never become the answer key.
   for joint in [0,1]:
    def solve(d):
     pr=r.permutation(len(d));pc=r.permutation(len(d))
     return pc[fitmat(d[pr][:,pc],joint)][np.argsort(pr)]
    directions=solve(a);speed=solve(b)
    m=(speed[:,None]*4+directions[None]).reshape(-1)
    yield j,k,joint,directions,speed,m
def lecture_tables():
 for method in routes():
  x=original(method)
  for j in range(4):
   s=x[:,j]if j<3 else x.mean(1)
   for scheme in ['free','bijective']:
    answer=np.stack([fitmat(v,scheme=='bijective')for v in s])
    yield method,j,scheme,answer
def generate_programs():
 payload={}
 for j,k,a,dirs,rate,mapping in token_maps():
  payload[f'lex_{j}_{k}_{a}']=mapping
 for method,j,scheme,op in lecture_tables():
  payload[f'law_{method}_{j}_{scheme}']=op
 np.savez_compressed('models/teacher_codes.npz',**payload)
if __name__=='__main__':generate_programs()
