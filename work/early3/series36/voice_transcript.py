# Convert anonymous readouts into reconstructed Mel via the unchanged decoder. The fixed evaluator never selects a state.
from voice_self import *
from voice_extract import load
from speech36 import AudioMachine
torch.set_num_threads(1)
@torch.inference_mode()
def run():
 for i in range(6):
  dest=Path(f'raw/voiceScores_{i}.npz')
  if dest.is_file():continue
  tic=time.time()
  teacher=AudioMachine()
  teacher.load_state_dict(torch.load(f'models/speech_{i}.pt',weights_only=True,map_location='cpu'))
  teacher.eval().requires_grad_(False)
  machine=load(i)
  db=dict(np.load(f'raw/voiceWrite_{i}.npz'))
  reference=np.load(f'raw/voiceNative_{i}.npz')
  data=np.load(f'data/voiceArrays_{i}.npz')
  x=np.load(f'models/say_{i}.npz')
  rows={}
  def lookup(sig):
   return torch.cat([teacher(inp).argmax(1)for inp in torch.tensor(sig).split(256)]).numpy()
  for k in ('E','V'):
   rows['original'+k]=lookup(data[k])
   rows['reconstruction'+k]=lookup(reference['decoded'+k])
  for name in ['code','mean']:
   # Test the first 64 counterfactual writes on the native full model too.
   w=torch.tensor(db['weight'][0,0,:64])@torch.tensor(x[name]).reshape(10,144)
   q=machine(torch.tensor(data['E'][:64]),writes=w.reshape(-1,3,48))[0]
   y=machine.out(torch.tensor(db[name][0,0,:64])).reshape(-1,40,48)
   torch.testing.assert_close(q,y,atol=1.0e-5,rtol=1.0e-5)
   for key in ['bank_'+name,name]:
    z=torch.tensor(db[key].reshape(-1,48))
    ans=[]
    for batch in z.split(256):
     mel=machine.out(batch).reshape(-1,40,48)
     ans.append(teacher(mel).argmax(1))
    rows[key]=torch.cat(ans).numpy().reshape(db[key].shape[:-1])
    print(i,key,round(time.time()-tic,2),flush=True)
  np.savez_compressed(dest,**rows)
if __name__=='__main__':run()
