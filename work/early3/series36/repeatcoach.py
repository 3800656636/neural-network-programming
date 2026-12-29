from coach import *
@torch.inference_mode()
def experiment(reps=24):
 z=np.load('raw/B_auto.npz');rows=[];trace={}
 allpairs=tk(list(itertools.product(range(96),range(5))))
 keys=[(k,s)for s in extra for k in spec]
 nets={key:getnet(*key)for key in keys}
 codes={key:torch.from_numpy(z[f'{key[0]}_{key[1]}_code'])for key in keys}
 effects={k:signature(nets[k],codes[k])for k in keys}
 raw={k:qc(nets[k],*allpairs.T)for k in keys}
 r=np.random.default_rng(1399320);n=384;choice=[16,64,384]
 # Training labels never include branch results; scoring is against the independent next position and velocity.
 tcal=programs(n*reps,883746,1);scal=r.integers(96,size=n*reps)
 real=tk(simulate(scal,tcal)[0][0,:,0])
 ix=tk(scal*5+tcal[:,0,0]);ca=tk(tcal[:,0,1]);cb=tk(tcal[:,0,2])
 N=4096;prog=programs(N,628119,r.integers(2,8,N));st=r.integers(0,96,N);im=emit(tk(st),731119)
 ref,ts=simulate(st,prog);data=(prog,im,st,ref,ts)
 rowlabels=[];audit={}
 # Exhaustive microtest of all code choices on correct prefixes. By first-disagreement induction this yields exact sequence success.
 idx=np.repeat(np.arange(N),ts);tm=np.where(np.arange(len(ref))[None]<ts[:,None])[1]
 pre=np.concatenate([np.stack([st,st*0,st*0,st*0,st*0],1)[None],ref[:-1]])
 state,_,p,c,_=tk(pre[tm,idx]).T
 tokens=tk(prog[idx,p]);ids=state*5+tokens[:,0]
 goal=tk(ref[tm,idx])
 for k in keys:
  name,s=k;f=nets[k];m=load_machine(S[extra.index(s)%3])
  base=raw[k];co=codes[k];banks=torch.cat([base,co])
  mapping=torch.arange(480)
  layout=[mapping];src=[k]
  for donor in keys:
   if donor[1]==s:continue
   rep=torch.cdist(raw[donor],codes[donor]).argmin(1)
   trans=(effects[donor][:,None]!=effects[k][None]).float().mean(-1).argmin(1)
   layout.append(480+trans[rep]);src.append(donor)
  layout=torch.stack(layout)
  responses=[]
  for val in [base[ix]]+[q[None].expand(len(ix),-1)for q in co]:
   action=f.choose(cat(val,one(ca,5),one(cb,5))).argmax(1)
   responses.append((m['body'].code(tk(scal),action)==real).int())
  hits=torch.stack(responses).view(len(responses),reps,n)
  repset=[mapping[None]];params=[('native',0,0,k)];inst=ix.view(reps,n)
  for b in choice:
   fit=hits[:,:,:b]
   gain=torch.zeros(reps,len(responses),480,dtype=torch.long)
   gain.scatter_add_(2,inst[:,:b,None].transpose(1,2).expand(-1,len(responses),-1),fit.permute(1,0,2).long())
   opt=gain.argmax(1);local=torch.where(opt>0,opt-1+480,mapping[None])
   repset.append(local);params.extend([('local',b,j,k) for j in range(reps)])
   # Whole candidate tables selected with the same single-stage outcomes.
   candidate=torch.where(layout<480,0,layout-479)
   vals=torch.stack([gain[:,d,mapping].sum(1) for d in candidate])
   for mode,win in [('screen',vals.argmax(0)),('excludeSelf',vals[1:].argmax(0)+1),('random',tk(r.integers(1,len(src),size=reps)))]:
    repset.append(layout[win]);params.extend([(mode,b,j,src[w])for j,w in enumerate(win.tolist())])
  tables=torch.cat(repset)
  eq=[]
  for j in range(len(co)+1):
   q=base[ids] if j==0 else co[j-1][None].expand(len(ids),-1)
   a=f.choose(cat(q,one(tokens[:,1],5),one(tokens[:,2],5))).argmax(1)
   next=m['body'].code(state,a)
   pc,ct,end=split(f.flow(cat(q,one(tokens[:,3],2),one(tokens[:,4]-1,5),one(p,8),one(c,5))),[8,5,2])
   eq.append((torch.stack([next,a,pc,ct,end],1)==goal).all(1))
  ok=torch.stack(eq).numpy()
  observed=(m['eye'].code(im)==tk(st)).numpy()
  comp=[]
  for v in tables:
   rule=torch.where(v<480,0,v-479)
   hit=ok[rule[ids].numpy(),np.arange(len(ids))]
   comp.append(observed&np.logical_and.reduceat(hit,ts.cumsum()-ts))
  comp=np.array(comp)
  for j in [0,1,1+reps,2+reps*5]:
   live=evaluate(m,'external',data,s,Table(f,banks[tables[j]]))[:,0]<0
   assert (comp[j]==live).all(),(k,j,(live!=comp[j]).sum())
  native=comp[0]
  for (meth,b,j,dk),hit in zip(params,comp):
   rows.append(dict(model=name,seed=s,mode=meth,budget=b,repetition=j,n=N,donor=dk[0],donorSeed=dk[1],complete=hit.mean(),gained=(hit&~native).mean(),lost=(native&~hit).mean(),selected=int(dk!=k)))
  audit[name+'_'+str(s)]=comp
  print(k,len(params),np.round([comp[0].mean(),comp[1:1+reps].mean(),comp[1+reps:1+2*reps].mean()],4),flush=True)
 dump('summary/H2_repeat.csv',rows)
 atomicnp('raw/H2_repeat.npz',**audit)
if __name__=='__main__':experiment()
