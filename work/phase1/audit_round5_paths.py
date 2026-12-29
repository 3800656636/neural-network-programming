"""Paired test of the two recurrent paths into round five, keeping the full context and action fixed."""
from train import *
from audit import ci
@torch.inference_mode()
def run():
 m=load();sha=digest(m)
 X,A,I=make(['combo'],range(50))
 data=[]
 for x,a in zip(X.split(16),A.split(16)):
  capture=[]
  h=m.make.register_forward_pre_hook(lambda mod, args:capture.append(args[0]))
  p=m(x[:,:3],a)[0]
  h.remove()
  ctx,prev,d,tick=capture[-1].split([512,256,128,64],-1)
  u=m.action(a.flatten(-2))[:,-1,None].expand(-1,144,-1)
  now=x[:,2]
  def last(mem,change):
   prop=m.make(torch.cat((ctx,mem,change,tick),-1))
   gate=m.compare(torch.cat((ctx,mem,prop),-1)).softmax(-1)
   merged=mem*gate[...,:1]+prop*gate[...,1:]
   delta=m.generator(torch.cat((merged,now,u),-1))
   return now+(delta+m.mix(delta.transpose(1,2).reshape(-1,128,12,12)).flatten(2).transpose(1,2))*m.scale.exp()
  assert torch.equal(last(prev,d),p[:,-1])
  preds=dict(full=p[:,-1],first=p[:,0],no_prev=last(0*prev,d),no_delta=last(prev,0*d),reset_both=last(prev*0,d*0),swap_both=last(prev.roll(5,0),d.roll(5,0)))
  data.append(torch.stack([(q-x[:,3]).square().mean((1,2)) for q in preds.values()],1).cpu().numpy())
 raw=np.concatenate(data)
 episodes=np.stack([raw[I[:,1]==i].mean(0)for i in range(50)]).astype(float)
 summary={}
 for j,name in enumerate(preds):
  v=episodes[:,j];r=episodes[:,0]
  summary[name]=dict(mse=v.mean(),penalty_percent=ci(100*(v/r-1)),worse=int((v>r).sum()))
 assert sha==digest(m)
 out=dict(sha=sha,windows=len(X),summary=summary,episodes=episodes.tolist())
 Path('runs/round5_paths.json').write_text(json.dumps(out,indent=2))
 print(summary)
if __name__=='__main__':run()
