"""Select one original gate on the basis of causal response, on the fit split alone.
All sites are local in the last recurrent update, aside from the generator's 3x3 mix.
The 9 offset classes can be edited independently. A single-address verification follows.
"""
from wrist_read import *
from lock_d2 import seal
def lockmode():
 seal('wc_method',[P/'wrist_causal.md',P/'lock_w_method.json',Path('final/wrist_select.py'),Path('final/grade_wc.py')])
def locktest():
 seal('wc_prediction',[M/'wrist_causal.pt',R/'wc_fit.json',R/'wc_output.json',P/'lock_w_prediction.json'])
def replaced(m,x,h,ids,donor):
 B=len(ids);v=donor[ids]-h[:,3,ids]
 out=[]
 for j,t in enumerate(x.split(10)):
  adr=432+ids[None].expand(len(t),-1)
  edit=Program(adr,v[10*j:10*j+len(t)],v.new_ones((len(t),B)))
  out.append(query(m,t,program=edit)[2][:,-1,ids])
 return torch.cat(out)
def attach(m,x,h,rule,two,idx):
 z=x[idx:idx+1].clone()
 s=rule['at'][0]
 return dict(anchor=z,site=s,pre=h[idx,3,s].clone(),mid=two.mean(0),diff=(two[1]-two[0])*.5,rule=rule,sha=digest(m))
@torch.inference_mode()
def fitcausal():
 m=loadw();auto=rules(m)['auto'];x,op,_=sampled()
 _,h,G,_=record(m,x);g=G[:,-1]
 y,stat=modes(h,record(m,op)[1])
 proto=torch.stack([h[~y,3].mean(0),h[y,3].mean(0)])
 assert (proto-auto['basis'][:,3]).abs().max()<1.e-6
 g0=g[~y].double().mean(0);g1=g[y].double().mean(0)
 sign=(g1>g0)*2-1;th=(g1+g0)*.5
 ids=torch.arange(g.shape[1],device=x.device);row=ids//12;col=ids%12
 raw=torch.zeros(2,len(x),144,device=x.device)
 for j in range(9):
  adr=ids[(row%3*3+col%3)==j]
  for t in range(2):raw[t][:,adr]=replaced(m,x,h,adr,proto[t])
 a=sign*(raw-th);margin=torch.minimum(-a[0],a[1])
 wins=(margin>0).sum(0);site=int(wins.argmax());idx=int(margin[:,site].argmax())
 rule=dict(at=[site],center=float(th[site]),scale=float(abs(g1[site]-g0[site])*.5),sign=int(sign[site]))
 norm=max(rule['scale'],1.e-9);one=ids[site:site+1]
 check=torch.stack([replaced(m,x,h,one,v).flatten()for v in proto])
 err=(check-raw[:,:,site]).abs().max()
 assert float(err)<1.e-5
 assert int((((check-th[site])*sign[site])[0]<0).logical_and(((check-th[site])*sign[site])[1]>0).sum())==int(wins[site])
 prior=auto['gate']['at'][0]
 dev=dict(sha=digest(m),statistics=stat,addresses=wins.tolist(),rule=rule,selected=int(wins[site]),prior=prior,prior_count=int(wins[prior]),
     history=idx,frac=float(wins[site]/len(x)),mean=[float(g0[site]),float(g1[site])],density=float(((bit(g,rule)>0)==y).float().mean()),
     raw=check[:,idx].tolist(),balance=float(margin[idx,site]/norm),deviation=float(err))
 state=attach(m,x,h,rule,proto[:,site],idx)
 torch.save(state,M/'wrist_causal.pt');save(R/'wc_fit.json',dev)
 print('individual fourth-round edits verified',site,'support',int(wins[site]),'/',len(y),'prior',int(wins[prior]),'error',float(err))
def srcw(m):
 v=torch.load(M/'wrist_causal.pt',map_location='cuda',weights_only=True)
 assert v['sha']==digest(m);return v
@torch.inference_mode()
def test():
 m=loadw();r=rules(m);src=srcw(m)
 with np.load(W/'blind_z.npz')as f:X=tensors(f['x'])
 x=X[:,3:6];packed=record(m,x)
 rule=src['rule'];q=dict(causal_gate=bit(packed[2][:,-1],rule).tolist())
 r['causal']=dict(gate=rule,basis=r['auto']['basis'])
 ret=causality(m,x,X[:,6],q,packed,r,'causal')
 save(R/'wc_output.json',dict(values=q['causal_gate'],tests=ret))
 print('predictions sealed',len(x))
if __name__=='__main__':
 lockmode()
 if 'fit'in sys.argv:fitcausal()
 if 'test'in sys.argv:test();locktest()

