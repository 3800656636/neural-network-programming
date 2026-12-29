# H2: a controlled sequence protocol on top of real held-speaker recordings. Rule terms acquired by the source sensor are transferred to a speech machine.
from speech36 import *
from scipy.optimize import linear_sum_assignment
def generate(f,s,yt,speaker,assigned):
 names,d=R.read_side(s);rows=[];oracle=[]
 # The synthetic link between modalities is defined only in this generator. Neither corpus replays the other.
 r=np.random.default_rng(761990+f)
 bank=[np.flatnonzero((speaker!=f)&(yt==m)) for m in range(10)]
 for i in range(16):
  symbol=r.choice(10,size=8,replace=False)
  z=r.integers(250,size=8193);state=np.array(bank)[symbol[d['Chinese'][i]],z]
  rows.append(assigned[state])
  oracle.append(symbol)
 return d['motion'],d['uniformMotion'],np.array(rows),np.array(oracle)
def link(source,observed,l):
 # Select eight most frequent anonymous proposal clusters. Two other digits are outside this synthetic protocol.
 top=np.bincount(observed[:l+1],minlength=10).argsort()[::-1][:8]
 a=R.counts(source[:l+1]);b=R.counts(observed[:l+1],10)[top][:,top]
 score=b.ravel()[R.edges]@np.log(R.prob(a)).ravel()
 return top[R.per[score.argmax()]]
def port(key,tc,rule):
 # key maps named source commands to source codes. tc maps source codes to speech codes.
 ids=tc[key]
 inst=np.tile(np.arange(10),(len(rule),1))
 inst[:,ids]=ids[rule]
 return inst
def run():
 d=np.load('data/speech.npz');yt=d['target'];speaker=d['speaker']
 rows=[];audit={}
 for f in range(6):
  s=6101+f;z=np.load(f'raw/speech_{f}.npz')
  m=AudioMachine()
  m.load_state_dict(torch.load(f'models/speech_{f}.pt',map_location='cpu',weights_only=True));m.eval().requires_grad_(False)
  src=np.load(f'raw/cycle_{s}_shared_main.npz')['key']
  ix=speaker==f;q=z['assign'][ix];actual=yt[ix];base=z['logits'][ix].argmax(1)
  # Compute every possible frozen response before scoring the transported policies.
  rep=torch.from_numpy(z['proto']);x=torch.from_numpy(z['input'][ix])
  outputs=torch.stack([m.internal(x,u.expand(len(x),-1,-1))[0].argmax(1) for u in rep]).numpy()
  mot,other,speech,target=generate(f,s,yt,speaker,z['assign'])
  rules=np.load(f'raw/teach_{s}.npz')['rules'][::8][:32]
  archive={}
  for j in range(16):
   # Only the generator and the judge use "target", "actual" or output labels.
   variants={}
   for l in [128,512,2048]:
    variants[f'n{l}']=port(src,link(mot[j],speech[j],l),rules)
   variants['unshared']=port(src,link(other[j],speech[j],2048),rules)
   tok=target[j];ref=np.tile(np.arange(10),(len(rules),1));ref[:,tok]=tok[rules]
   inside=np.isin(actual,tok);correct=ref[:,actual]
   variants['output']=ref;variants['native']=np.tile(np.arange(10),(len(ref),1))
   # A label-informed upper bound on direct transfer.
   columns=outputs[:,0]
   assert np.all(outputs==columns[:,None]) and len(np.unique(columns))==10
   variants['guided']=port(np.arange(8),columns.argsort()[tok],rules)
   for mode,table in variants.items():
    if mode=='output':pred=ref[:,base]
    elif mode=='native':pred=np.tile(base,(len(ref),1))
    else:
     addr=table[:,q];pred=outputs[addr,np.arange(len(q))[None,:]]
     pred=np.where(addr==q,base,pred)
    score=(pred==correct)
    rows.append(dict(fold=f,sensor=s,world=j,mode=mode,rules=len(rules),uniqueRecordings=len(q),inside=int(inside.sum()),acc=score[:,inside].mean(),side=(pred[:,~inside]==base[None,~inside]).mean(),editOnBaseRight=score[:,inside&(actual==base)].mean()))
    audit[f'{f}_{j}_{mode}']=score
  print('speech→',f,len(rows),flush=True)
 dump('summary/H2_speech_world.csv',rows)
 dump('summary/H2_speech.csv',R.agg(rows,['mode'],['acc','side','editOnBaseRight']))
 atomicnp('raw/H2_speech.npz',**audit)
if __name__=='__main__':run()
