from families import *
def run():
 d=read(M/'family.json');ids=np.array(d['train_ids']);bank=[];templates=[]
 for k,word in enumerate(d['words']):
  seq=[];actions=[];events=[];names=[]
  for n in np.where(ids==k)[0]:
   t,i=d['order'][n];h,u=getep(t,i);b,e,q,yg=event(h)
   if e-q<17 or b<16:continue
   # Normalize to approach, approach end, closed hold, lift and arrival.
   idx=np.r_[np.linspace(1,b,11),np.linspace(q,e-1,11)].round().astype(int)
   a=idx[[4,13,17]].clip(0,len(u)-4)
   chunk=u[a[:,None]+np.arange(4)]
   seq.append(h[idx,:7]);actions.append(chunk);events.append(h[q,:3]);names.append([t,i])
  y=np.stack(seq);med=np.median(y,0)
  for j in range(len(med)):med[j,3:6]=Rot.from_rotvec(y[:,j,3:6]).mean().as_rotvec()
  templates.append(dict(word=word,way=med.tolist(),sources=names,grasp=events and np.array(events).tolist()))
  bank.append(np.median(np.stack(actions),0))
  print(k,word,len(names),'disp mm',np.std(events,0)*1000)
  for j,v in enumerate(med):
   if j>=9 or j in [1,5,7]:
    print(j,v[:3].round(3),Rot.from_rotvec(v[3:6]).as_euler('xyz').round(3),round(v[6],3))
 save(M/'paths.json',templates);np.save(M/'probes.npy',np.stack(bank))
if __name__=='__main__':run()
