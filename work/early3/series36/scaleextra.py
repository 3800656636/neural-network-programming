from scale import *
from ganswers import describe
def panels():
 out=[]
 main=['plain','gated','basis']
 for size in [100000,1000000,10000000]:
  out.append(('reference',size,main+['bank'],{}))
  out.append(('data2k',size,main,dict(n=2048)))
 for j,n in [('short',384),('long',6144)]:
  out.append((j,1000000,main,dict(steps=n)))
 for size in [1000000,10000000]:
  for j,lr in [('half',.5),('double',2)]:out.append((j,size,main,dict(lrscale=lr)))
 for size in [100000,500000,5000000,10000000]:
  out.append(('compute',size,main,dict(steps=round(1536*1000000/size))))
 for size in [2500,10000,40000]:out.append(('tiny',size,main,{}))
 return out
def main(which='all'):
 print(gpuinfo(),flush=True)
 for s in SEEDS:
  for tag,size,methods,kwargs in panels():
   if which!='all' and which!=tag:continue
   for mode in methods:
    fit(size,mode,s,'sensitivity_'+tag,**kwargs)
    gc.collect();torch.cuda.empty_cache()
 for tag in sorted(set(k[0]for k in panels())):describe('sensitivity_'+tag)
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'all')
