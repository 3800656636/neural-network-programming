"""Frozen paired lesion tests. Run from workspace with the environment recorded in the results."""
import os,sys,math,json,hashlib,shutil
from pathlib import Path
import numpy as np,torch
here=Path(__file__).resolve()
root=here.parents[3]
out=root/'outputs/神经网络编程/消融_20261229/architecture';out.mkdir(parents=True,exist_ok=True)
os.chdir(root/'work/phase1')
sys.path.insert(0,str(Path.cwd()))
from train import NSM,Program,make,digest
torch.set_num_threads(2)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(file,d): (out/file).write_text(json.dumps(d,indent=2,ensure_ascii=False,default=lambda v:v.tolist()),encoding='utf8')
tasks=['cup','stove','pan']
A=['full','no_competition','no_register_carry','fixed_comparator','equal_comparator']
cal_gate=None
def forward(m,z,a,arm='full',program=None):
 b=len(z);u=m.action(a.flatten(-2))[:,:,None].expand(-1,-1,144,-1)
 old=m.observe(torch.cat((z[:,:-1],z[:,1:]-z[:,:-1],u[:,:-1]),-1))
 x=z[:,-1];hist=m.memory(old.transpose(1,2).flatten(-2))
 l=hist@m.queries.T/16
 slots=(l-math.log(15)).sigmoid() if arm=='no_competition' else l.softmax(-1)
 bank=slots.transpose(1,2)@hist/slots.sum(1).unsqueeze(-1).clamp_min(.0001)
 ctx=m.context(torch.cat((x+m.pos,hist,slots@bank,u[:,-1]),-1))
 prev=torch.zeros_like(hist);d=torch.zeros_like(x)
 trace=[];pred=[];gates=[]
 for k in range(5):
  if arm=='no_register_carry':prev=torch.zeros_like(prev)
  tick=m.step[k].expand(b,144,64)
  raw=m.make(torch.cat((ctx,prev,d,tick),-1))
  prop=raw if program is None else program(k,raw)
  if arm=='fixed_comparator':gate=cal_gate[k].expand(b,-1,-1)
  elif arm=='equal_comparator':gate=prev.new_full((b,144,2),.5)
  else:gate=m.compare(torch.cat((ctx,prev,prop),-1)).softmax(-1)
  prev=prev*gate[...,:1]+prop*gate[...,1:]
  delta=m.generator(torch.cat((prev,x,u[:,-1]),-1))
  d=(delta+m.mix(delta.transpose(1,2).reshape(b,128,12,12)).flatten(2).transpose(1,2))*m.scale.exp()
  trace.append(prop);pred.append(x+d);gates.append(gate)
 return torch.stack(pred,1),torch.stack(trace,1),torch.stack(gates,1),slots
def interval(d,group):
 means=np.array([np.mean(d[group==k],dtype='d')for k in np.unique(group)])
 boots=np.random.default_rng(173).choice(means,(10000,len(means))).mean(1)
 return dict(delta=float(means.mean()),ci95=np.quantile(boots,[.025,.975]),positive=int((means>0).sum()),negative=int((means<0).sum()),groups=len(means))
def load(name):return torch.load('final/model/'+name+'.pt',map_location='cuda',weights_only=True)
@torch.inference_mode()
def main():
 global cal_gate
 m=NSM().cuda().eval().requires_grad_(False)
 s=load('tri');m.load_state_dict(s['net']);rule=load('hold_cup')
 assert digest(m)==s['sha']==rule['sha']
 X,U,_=make(tasks,range(5))
 cal_gate=torch.cat([m(x[:,:3],u)[2] for x,u in zip(X.split(8),U.split(8))]).mean(0)
 np.save(out/'fixed_gate.npy',cal_gate.cpu().numpy())
 del X,U
 X,U,ii=make(tasks,range(45,50))
 print('forecast',X.shape,flush=True)
 errs={k:[]for k in A}
 for x,u in zip(X.split(8),U.split(8)):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   ref=m(x[:,:3],u)
   for arm in A:
    pred=forward(m,x[:,:3],u,arm)
    if arm=='full':assert all(torch.equal(v,w) for v,w in zip(pred,ref))
    errs[arm].extend((pred[0][:,-1]-x[:,3]).square().mean((1,2)).cpu().numpy())
 group=ii[:,0]*100+ii[:,1]
 errs={k:np.array(v)for k,v in errs.items()}
 np.savez_compressed(out/'forecast.npz',ids=ii,**errs)
 result=dict(weights=digest(m),device=torch.cuda.get_device_name(),torch=torch.__version__,n=len(ii),source=sha(here),machine=sha('machine.py'),tasks=tasks)
 result['forecast']={}
 for k,v in errs.items():
  result['forecast'][k]=dict(window_mse=v.mean(),vs_full_episode_paired=interval(v-errs['full'],group),by_task_mse={a:v[ii[:,0]==i].mean()for i,a in enumerate(tasks)})
 print(result['forecast'],flush=True)
 result['archived_forecast']=json.load(open('final/record/forecast_tri.json'))['test']
 assert abs(result['archived_forecast']-errs['full'].mean())<.00003
 del X,U
 for task in ('cup','pan'):
  f=np.load(f'final/data/grip_{task}_verify.npz')
  data=torch.as_tensor(f['x'],device='cuda',dtype=torch.float);ids=f['ids']
  ep=np.array([i.split('_')[1]for i in ids])
  arr={k:[]for k in A+['external','inline','wrong','disabled']}
  for b in data.split(8):
   x=b[:,:3]
   a=x.new_zeros(len(x),3,4,7);a[:,:,:,6]=1.;a[:,-1,:,1]=.32
   ref=m(x,a)
   sign=(ref[2][:,-1,91,1]>.5).long()
   values=rule['proto'][1-sign,3,91]-ref[1][:,3,91]
   ad=torch.full((len(x),1),3*144+91,dtype=torch.long,device='cuda')
   def inline(k,h):
    if k!=3:return h
    q=h.clone();q[:,91]+=values
    return q
   for k in arr:
    prog=None
    if k=='inline':prog=inline
    if k in ('external','wrong','disabled'):
     prog=Program(ad if k!='wrong' else ad-91,values[:,None,:],x.new_full((len(x),1),float(k!='disabled')))
    p,h,g,s=forward(m,x,a,k,prog)
    if k in ('full','disabled'):assert all(torch.equal(v,w)for v,w in zip(ref,(p,h,g,s)))
    if k=='external':saved=(p,h,g,s)
    if k=='inline':assert all(torch.equal(v,w)for v,w in zip(saved,(p,h,g,s)))
    read=-((h[:,-1]-rule['base'])*rule['axis']).sum((1,2))/rule['norm']
    arr[k].append(torch.stack([read,.5-g[:,-1,91,1],(p[:,-1]-b[:,3]).square().mean((1,2))],1).cpu().numpy())
  arr={k:np.concatenate(v)for k,v in arr.items()}
  prior=json.load(open(f'final/record/confirm_{task}.json'))
  assert ids.tolist()==prior['ids']
  y=np.array(prior['labels'],bool)
  np.savez_compressed(out/(task+'.npz'),ids=ids,label=y,**arr)
  result[task]={}
  for k,v in arr.items():
   ok=(v[:,0]>0)==y
   baseline=(arr['full'][:,0]>0)==y
   gate=v[:,1]>0
   changes=gate!=(arr['full'][:,1]>0)
   res=dict(mode_correct=int(ok.sum()),mode_delta=interval(ok*1.-baseline,ep),gate_correct=None if k.endswith('comparator') else int((gate==y).sum()),gate_flips=None if k.endswith('comparator') else int(changes.sum()),mse=v[:,2].mean())
   result[task][k]=res
  print(task,result[task],flush=True)
  assert result[task]['full']['mode_correct']==round(prior['metrics']['mode']['acc']*160)
  assert result[task]['external']['gate_flips']==prior['causal']['1x1']['exchange']['count']
 result['peak_vram_mb']=torch.cuda.max_memory_allocated()/1e6
 result['checks']='Matched archived forecasts, hold labels and exchange counts. Inline and external interventions bit-exact. Disabled and unedited bit-exact.'
 assert digest(m)==result['weights']
 save('results.json',result);shutil.copy(here,out/here.name)
if __name__=='__main__':main()
