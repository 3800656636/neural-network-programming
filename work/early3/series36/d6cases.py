from corridor import *
d=np.load('data/compiled.npz');n=len(d['multi'])
x={};answer={}
for i,k in enumerate(d.files):
 j=i if k not in ['noise','reverse'] else 1
 st=torch.randint(96,(n,),generator=gen(761612+j*71))
 im=emit(st,761313+j*11,ood=k=='noise')
 x[k]=im; answer[k]=st
atomicnp('data/camera.npz',**x)
atomicnp('data/d6answer.npz',**answer)
print('inputs',list(x),n)
