from shield import *
@torch.inference_mode()
def calculate(t):
 X=tensors(np.load(D/f'fresh_{t}.npz')['x']);m=getnet('k4'if t=='bowl'else 'tri')
 j=Junction(m,t);r=j.run(X[:,:3],X[:,4],True)['log']
 H=tube(m,X[:,:3])[1]
 ref=j.s['ext']['base']
 print(t,'gate',tube(m,X[:,:3])[2][:,:,j.s['sites'],1].mean((0,2)).tolist(),flush=True)
 out={}
 for k,v in r.items():
  out[k]=v.cpu().numpy().tolist()
  if k in ('raw','relative','wrist','protected','affinity','mean'):
   print(k,'std',v.std(0).mul(1000).round().tolist(),'diff to raw',(v-r['raw']).abs().mean().mul(1000).item(),flush=True)
 save(R/f'{t}_blind.json',out)
if __name__=='__main__':
 for k in sys.argv[1:]:calculate(k)
