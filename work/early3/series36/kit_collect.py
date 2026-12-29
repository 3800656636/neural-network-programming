from pathlib import Path
import numpy as np,shutil,ast
K=Path('kit30')
def text(src):return Path(src+'.py').read_text('utf-8-sig')
def select(src,*names):
 code=text(src)
 return '\n'.join(ast.get_source_segment(code,k)for k in ast.parse(code).body if getattr(k,'name',None)in names)+'\n'
def emit(name,x): (K/(name+'.py')).write_text(x,encoding='utf-8')
for name in ['thirty_closed','thirty_complete','thirty_only']:
 emit(name,text(name))
emit('frozen_numpy',text('frozen_numpy').split('def dictionary')[0]+select('frozen_numpy','dense'))
emit('word_source','import numpy as np\n'+select('thirty_world','produce','encode','texts'))
emit('support','from frozen_numpy import *\n'+select('thirty_discover','calibrate')+select('thirty_feedback','separate'))
training=select('thirty_train','train')
training=training[training.index(' torch.manual_seed'):training.index('  stats=')].replace("obs=torch.from_numpy(np.load(f'data/words30/camera_{s}.npz')['train'])","obs=torch.from_numpy(frames)")
emit('train_net','import numpy as np, math, time, torch\nfrom torch import nn\nimport torch.nn.functional as F\ntorch.set_num_threads(1)\ndef npar(x):return sum(p.numel()for p in x.parameters())\n'+select('sensor','Sensor')+'def train(s,frames):\n'+training+' return weights\n')
sensors={}
for s in range(6201,6209):
 with np.load(f'models/letters_{s}.npz')as d:
  weights={k:v for k,v in d.items()if '.'in k}
  assert sum(v.size for v in weights.values())==9508
  np.savez_compressed(K/'weights'/str(s),**weights)
 with np.load(f'data/words30/vault_{s}.npz')as db:sensors[str(s)]=db['axes']
np.savez_compressed(K/'weights'/'axes.npz',**sensors)
import sys
sys.path.insert(0,str(K))
from simulator import make
for s in range(6201,6209):
 ca,(g,t,dg,dt,nt,x,observe),(a,b,c),(order,l,v,e,words)=make(s)
 def get(k):return np.load(f'data/words30/{k}_{s}.npz')
 for name,z in ca.items():assert np.array_equal(get('camera')[name],z)
 for key,z in zip(['guard','rule','doubleG','doubleT','nearT'],[g,t,dg,dt,nt]):
  assert np.array_equal(get('robustLanguage')[key],z)
 assert np.array_equal(x,get('robustInput')['frames'])
 Y=np.load(f'data/words30/rb_{s}_clean.npy')[0]
 assert all(np.array_equal(observe(j,h,i),Y[j,h,i])for j,h,i in np.ndindex(Y.shape[:3]))
 assert np.array_equal(c,get('input')['clips'])
 assert np.array_equal(b,get('deploy')['rule'])and np.array_equal(a,get('deploy')['guard'])
 assert np.array_equal(v,get('vault')['vectors']) and np.array_equal(e,get('truth')['answer'][64:])
 assert np.array_equal(order,get('truth')['actual'])and np.array_equal(l,get('vault')['held'])
 print(s,'simulator arrays identical',flush=True)
