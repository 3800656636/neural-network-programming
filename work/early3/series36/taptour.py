# Explicitly marked surrogates: a conventional Transformer has no native Writer. Match slot count, observation count, address protocol and task of the B3 blind test.
import astrong
from atrain import *
from recfinal import Machine,probe,lookup,pick
from recjudge import testset,step
from relate import agg
torch.set_num_threads(1)
class Tap(nn.Module):
 def __init__(self,model,part):
  super().__init__();self.model=model;self.part=part
 def forward(self,x,c,trace=False,patch=None):
  m=self.model
  h=m.proj(torch.cat([x,c[:,None].expand(-1,4,-1)],2));seq=[];states=[]
  for j in range(3):
   l=m.layers[j%len(m.layers)]
   b,n,d=h.shape
   q,k,v=l.qa(h).reshape(b,n,3,4,d//4).permute(2,0,3,1,4).unbind(0)
   y=h+l.proj(F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,n,d))
   f=l.mlp(y)
   p=f if self.part=='ff' else y+f
   seq.append(p)
   if patch is not None:p=patch(j,p)
   h=y+p if self.part=='ff' else p
   states.append(h)
  result=m.final(h)
  return (result,torch.stack(seq,1),torch.stack(states,1))if trace else result
def getmem(name,net,s,saved):
 f=Path(f'raw/tap_{name}_{s}.npz')
 if saved:f=Path(f'raw/trial_{name}_{s}.npz')
 start=states(4096,33471123+s);box=Machine(net,4096,s)
 if f.exists():
  tab={k:torch.tensor(v)for k,v in np.load(f).items()}
 else:
  tab=probe(box,start,4096)
  atomicnp(f,**tab)
 where=(start[0]==box.q[:,:1]).long().argmax(1)
 summary=dict(cycle=int(tab['cycle']),short=int(tab['short']),reverse=int(box.order[tab['rev']]==1),switch=int(box.order[tab['swap']]==2),location=float((where==tab['loc']).float().mean()))
 return tab,summary
@torch.inference_mode()
def case(net,label,s,source):
 # All deployments use address 0 and the neutral operation on both passes.
 tab,info=getmem(label,net,s,label in ['full','replace'])
 test=testset(s,4096);start=tuple(torch.from_numpy(test[k])for k in ['identity','prior','current'])
 ref=start;ans=start;prog=Machine(net,-0,s);score=[];a=[]
 if isinstance(net,Tap):
  x,c=encode(*start,commands(4096,1313)[0])
  torch.testing.assert_close(net(x,c),net.model(x,c))
 for i in range(8):
  _,p=prog.forward(ans)
  ix,speed=lookup(p,tab,4096,1)
  r=pick(p,tab,'condition',ix,speed)
  ans,_=prog.forward(ans,replay=r)
  y,mask,q=step(ref[1].numpy(),ref[2].numpy(),0)
  a.append((speed.numpy()==q).mean());ref=ref[0],ref[2],torch.tensor(y)
  score.append((ref[2]==ans[2]).all(1).numpy())
 sc=np.stack(score)
 if label in ['full','replace']:
  f=np.load(f'raw/executed_{label}_{s}_4096.npz')['primary_seq']
  out0=np.load(f'raw/executed_{label}_{s}_4096.npz')['primary_first']
  assert abs(sc.all(0).mean()-next(float(v['whole'])for v in read('summary/B3_frozen_seed.csv')if v['model']==label and int(v['seed'])==s and int(v['k'])==4096 and v['mode']=='primary'))<.002
 pth=Path('raw')/'strongA'/f'{source}_{s}.npz'
 info.update(params=npar(net),size=tab['key'].shape[1],read=float(a[0]),ordinary=float(np.load(pth)['trace'][:8,:,2].all(0).mean()),first=sc[0].mean(),whole=sc.all(0).mean())
 atomicnp(f'raw/tapresult_{label}_{s}.npz',path=sc)
 return dict(model=label,seed=s,**info)
def run():
 rows=[]
 for s in range(4521,4526):
  for name in ['tiedAtt','threeAtt','p_noGate','state','replace','full']:
   orig=getnet(name,s,'strongA')
   for part in (['ff','block'] if name.endswith('Att')else ['native']):
    net=Tap(orig,part) if part!='native'else orig
    label=name+'_'+part if part!='native'else name
    fn=Path(f'raw/tapresult_{label}_{s}.json')
    if not fn.exists():jdump(fn,case(net,label,s,name))
    r=json.loads(fn.read_text());rows.append(r)
    print(label,s,round(r['whole'],4),r['cycle'],r['short'],r['reverse'],r['switch'],flush=True)
    dump('summary/B3_tap_seed.csv',rows)
    dump('summary/B3_tap.csv',agg(rows,['model'],list(rows[0])[2:]))
if __name__=='__main__':run()

