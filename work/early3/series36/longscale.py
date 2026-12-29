from scale import *
torch.set_num_threads(1)
SEEDSET=[9041,9042,9043]
def train(size,kind,s):
 f=Path(f'raw/longG/{size}_{kind}_{s}')
 f.parent.mkdir(exist_ok=True)
 if f.with_suffix('.json').exists():return
 torch.manual_seed(218172+s)
 net=ScaleNet(size,kind).cuda()
 x,a,k,t=training(701600+s)
 if kind=='basis':
  with torch.no_grad():
   for j in range(OPS):
    v=(t-x)[a==j][:512]
    net.bank[j].copy_(torch.linalg.svd(v.double(),full_matrices=False)[2][:2].float())
  net.bank.requires_grad_(False)
 lr=.0028*min(1,(160/max(net.w,180))**.85)
 N=4096;tic=time.time()
 log=[];result={}
 val=training(3453910,N)
 def loss(i):return (net(x[i],a[i])-t[i]).square().mean()
 @torch.no_grad()
 def record(step,v):
  y=torch.cat([net(val[0][i:i+512],val[1][i:i+512])for i in range(0,N,512)])
  ok=float(((((y-val[3])@Q.T).reshape(-1,4,2).norm(dim=2)).amax(1)<=.1).float().mean())
  log.append(dict(step=step,loss=float(v),val1=ok,sec=time.time()-tic))
  if not np.isfinite(log[-1]['loss']):raise ArithmeticError('training divergence')
  if step==1536:
   for tag,flag in [('in',False),('out',True)]:
    e,side=evalnet(net,truth(N,7342812+flag*100,32,flag))
    result[tag+'Mid']=cpu(e)
  print('learning',size,kind,s,step,round(time.time()-tic,1),float(v),flush=True)
 torch.cuda.reset_peak_memory_stats()
 graphlearn(net,loss,6144,512,len(a),4982+s,lr,.001,record,[512,1024,1536,2048,3072,4096,5120,6144])
 stats=dict(size=size,mode=kind,seed=s,params=npar(net),lr=lr,updates=6144,batch=512,samples=len(x),seconds=time.time()-tic,loss=log[-1]['loss'],maxMB=torch.cuda.max_memory_allocated()//1048576)
 with torch.no_grad():
  for tag,flag in [('in',False),('out',True)]:
   p=truth(N,7342812+flag*100,32,flag)
   e,side=evalnet(net,p)
   assert torch.isfinite(e).all()
   result[tag]=cpu(e);result[tag+'Side']=cpu(side)
   for name in [tag,tag+'Mid']:
    for j in [1,4,8,16,32]:
     stats[name+str(j)]=float((np.amax(result[name][:j],0)<=.1).mean())
   for label,threshold in [('tight',.05),('loose',.2)]:
    stats[tag+label]=float((np.amax(result[tag][:16],0)<=threshold).mean())
 atomicnp(f.with_suffix('.npz'),**result)
 if s==SEEDSET[0]or size<100000000:torch.save(net.state_dict(),f.with_suffix('.pt'))
 jdump(f.with_suffix('.json'),dict(stats=stats,curve=log))
 print('final',size,kind,s,round(stats['in32'],4),round(stats['out32'],4),round(stats['seconds'],1),flush=True)
def main():
 print(gpuinfo(),flush=True)
 entries=[(100000,m,s)for s in SEEDSET for m in ['plain','gated','basis']]
 for s in SEEDSET:
  entries.extend([(10000000,m,s)for m in ['plain','gated','basis']])
  entries.extend([(100000000,m,s)for m in ['plain','basis']])
 entries.extend([(100000000,'gated',s)for s in SEEDSET])
 for args in entries:
  train(*args)
  gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
