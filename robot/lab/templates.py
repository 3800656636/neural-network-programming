"""Build anonymized trajectory libraries only from single-skill demonstrations. Low level controller calibration."""
from body import *
def paths(key='A'):
 d=read(M/f'align_{key}.json')
 policies=[];traces=[]
 for k in range(len(d['proposals'])):
  ids=np.flatnonzero(np.array(d['fit']['ids'])==k)
  # Split at recurrent effector-state changes if present. Use the known robot motor convention only here.
  mode=np.mean([np.mean(d['fit']['mode'][i])for i in ids])
  toggle=bool(mode>.1)
  H=[];actions=[];valid=[];examples=[]
  for i in ids:
   f=seq(i);p=f['pos'];ori=f['ori'];u=f['u'];w=f['grip'][:,0]-f['grip'][:,1]
   if toggle:
    r=event(i)
    if r is None or r['dt']<20 or r['changes']!=1:continue
    b=r['t'];end=r['stop']
    t=np.r_[np.linspace(1,b,11),np.linspace(min(b+8,end-1),end-1,11)]
   else:t=np.linspace(1,len(p)-1,21)
   idx=t.round().astype(int)
   H.append(np.c_[p,ori,w][idx]);valid.append(i)
   # Phase references are short chunks drawn only from pre-existing single-skill demonstrations.
   j=np.linspace(2,len(f['a'])-1,8).round().astype(int)
   actions.append(f['a'][j])
   examples.append(np.c_[p,ori])
  A=np.stack(H)
  mean=np.median(A,axis=0)
  for j in range(len(mean)):
   q=Rot.from_rotvec(A[:,j,3:6]).mean()
   mean[j,3:6]=q.as_rotvec()
  policies.append(dict(toggle=toggle,mean=mean.tolist(),ids=np.array(valid).tolist()))
  traces.append(np.median(np.stack(actions),axis=0))
  print('model',key,'cluster',k,toggle,len(valid))
  if key=='A':
   for j,a in enumerate(mean):
    print(j,a[:3].round(3),Rot.from_rotvec(a[3:6]).as_euler('xyz').round(2),round(a[6],3))
 (M/f'templates_{key}.json').write_text(json.dumps(policies))
 np.save(M/f'templates_{key}.npy',np.array(traces).astype('f'))
if __name__=='__main__':
 for key in 'AB':paths(key)


