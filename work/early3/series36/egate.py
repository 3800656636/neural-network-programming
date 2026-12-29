from econtrol import *
# Same parameters as the no-intermediate-label ablation; keep soft values at deployment.
class KeepSoft(Soft):
 def forward(self,s,t,p,c):
  v=self.guard(cat(obsfeat(s),one(t[:,0],5)))
  q=v.softmax(1)
  ac=self.choose(cat(q,one(t[:,1],5),one(t[:,2],5)))
  flow=self.flow(cat(q,one(t[:,3],2),one(t[:,4]-1,5),one(p,8),one(c,5)))
  return cat(v,ac,flow)
def run():
 data=task(8192);rows=[]
 for s in S:
  m=load_machine(s)
  for mode in ['soft','softNoGuard']:
   for kind in [Soft,KeepSoft]:
    alt=kind().eval()
    alt.load_state_dict(torch.load(f'models/e1_{mode}_{s}.pt',map_location='cpu',weights_only=True))
    x=evaluate(m,mode,data,s,alt)
    rows.append(dict(seed=s,mode=mode,deploy=kind.__name__,p=(x[:,0]<0).mean()))
    print(rows[-1],flush=True)
 dump('summary/E1_soft.csv',rows)
if __name__=='__main__':run()

