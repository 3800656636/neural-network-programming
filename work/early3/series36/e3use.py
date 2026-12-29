# Same state, known address, change operation only. Control for the possibility of a command with no physical consequence.
import astrong
from atrain import *
from relate import agg
torch.set_num_threads(1)
@torch.inference_mode()
def challenge(model,s,panel):
 net=getnet(model,s,panel)
 original=digest(net)
 f=Path(f'raw/use_{panel}_{model}_{s}.npz')
 N=4096
 obs=states(N,19824571)
 actions=commands(N,23041961)[0]
 mask=obs[0]==actions[:,:1]
 a0=actions.clone();a0[:,1]=0
 x,c=encode(*obs,a0)
 native=predict(net,x,c)
 neutral=world(*obs,a0)
 data={};rows=[]
 for op in [1,2,3]:
  cmd=actions.clone();cmd[:,1]=op
  z,u=encode(*obs,cmd)
  goal=world(*obs,cmd)
  change=(neutral!=goal).any(1)
  for variant in ['real','address+1','noOp','codeBlank','wrongOp']:
   if variant=='real':t=cmd
   elif variant=='address+1':t=cmd.clone();t[:,0]=(t[:,0]+1)%4
   elif variant=='wrongOp':t=cmd.clone();t[:,1]=t[:,1]%3+1
   else:t=a0
   xu,cu=encode(*obs,t)
   if variant=='codeBlank':cu.zero_()
   y=predict(net,xu,cu)
   item=(y==goal).all(1)
   neutralOK=(native==neutral).all(1)
   physical=(y[mask]!=native[mask])
   intended=(y[mask]==goal[mask])
   keep=((y==native)|mask).all(1)
   records=dict(correct=item,neutral=neutralOK,change=change,hit=intended,changed=physical,keep=keep,clean=keep&intended&neutralOK)
   data[str(op)+'_'+variant]=torch.stack(list(records.values()),1)
   rows.append(dict(panel=panel,model=model,seed=s,op=op,variant=variant,allRate=item.float().mean().item(),n=int(change.sum()),effectSuccess=item[change].float().mean().item(),hits=intended[change].float().mean().item(),react=physical[change].float().mean().item(),protection=keep[change].float().mean().item(),both=records['clean'][change].float().mean().item(),neutral=neutralOK.float().mean().item()))
 assert digest(net)==original
 atomicnp(f,**data)
 return rows
def run():
 out=[]
 for panel,seeds,models in [('ring',S,['noProgram','passive','full','state','noForce','missing','noise','conflict','replace','onlyProduct','noGate','transformer']),('strongA',range(4521,4526),['tiedAtt','threeAtt','state','replace','full','p_noGate','p_noHist','p_noProgram'])]:
  for s in seeds:
   for name in models:
    f=Path(f'raw/use_{panel}_{name}_{s}.json')
    if not f.exists():jdump(f,challenge(name,s,panel))
    out.extend(json.loads(f.read_text()))
   print(panel,s,len(out),flush=True)
 dump('summary/E3_seed.csv',out)
 dump('summary/E3_op.csv',agg(out,['panel','model','op','variant'],list(out[0])[5:]))
 dump('summary/E3.csv',agg(out,['panel','model','variant'],list(out[0])[6:]))
if __name__=='__main__':run()
