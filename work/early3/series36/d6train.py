from tick import *
from corridor import *
def cel(y,targets,sz):
 return sum(F.cross_entropy(l.reshape(-1,n),t.reshape(-1)) for l,n,t in zip(y.split(sz,-1),sz,targets))
def train(m,func,it,n,bs,seed,lr=.003):
 opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.001)
 for j,ix in enumerate(torch.randint(n,(it,bs),generator=gen(seed))):
  if j==int(.8*it):opt.param_groups[0]['lr']=lr*.15
  opt.zero_grad(set_to_none=True);loss=func(ix);loss.backward()
  torch.nn.utils.clip_grad_norm_(m.parameters(),1.0)
  opt.step()
 return float(loss.detach())
def fit(seed):
 t0=time.time();torch.manual_seed(seed)
 m=Sense();b=Body();f=Factors();joint=Joint();aut=Auto()
 n=65536;v=torch.randint(96,(n,),generator=gen(seed+49030))
 im=emit(v,seed+380781);act=torch.randint(5,(n,),generator=gen(seed+9011))
 y=transit(v,act)
 l1=train(m,lambda i:cel(m(im[i]),[v[i]//4,v[i]%4],[24,4]),1300,n,256,seed+1001)
 l2=train(b,lambda i:cel(b(v[i],act[i]),[y[i]//4,y[i]%4],[24,4]),1200,n,256,seed+1002)
 st,t,pc,c,q,a,p2,c2,_=atomic(n,seed+2001)
 outputs=[q,a,p2,c2,(q==2).long()]
 sizes=[3,5,8,5,2]
 def loss(m,i,teacher):
  raw=m(st[i],t[i],pc[i],c[i],q[i]) if teacher else m(st[i],t[i],pc[i],c[i])
  return cel(raw,[r[i] for r in outputs],sizes)
 l3=train(f,lambda i:loss(f,i,True),2000,n,256,seed+1003)
 l4=train(joint,lambda i:loss(joint,i,False),2000,n,256,seed+1003)
 print(seed,'body',l1,l2,'control',l3,l4,round(time.time()-t0,2),flush=True)
 ar=make_ar(16384,seed+2093,steps=8);st,t,pc,c,q,a,p2,c2,_,prev=ar
 feat=cat(inputfeat(st,t,pc,c),hot(prev,5))
 outputs=[q,a,p2,c2,(q==2).long()]
 l5=train(aut,lambda i:cel(aut(feat[:,i])[0],[r[:,i]for r in outputs],sizes),1600,16384,64,seed+1004)
 mods=dict(eye=m,body=b,fact=f,joint=joint,auto=aut)
 torch.save({k:v.state_dict() for k,v in mods.items()},f'models/d6_{seed}.pt')
 print(seed,'auto',l5,'sec',round(time.time()-t0,2),'N',{k:npar(v)for k,v in mods.items()},flush=True)
if __name__=='__main__':
 for s in S:fit(s)

