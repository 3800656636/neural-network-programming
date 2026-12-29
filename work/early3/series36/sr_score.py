from sr_lock import *
from le_score import dist,points
def judge(key):
 return np.concatenate([np.load(root/'judge'/f'y{k}.npz')[key] for k in range(24,216,8)])
def center(q):
 t=q[...,4];return q[...,2:4]+45*np.stack([-np.sin(t),np.cos(t)],-1)
def main():
 g=np.load(root/'sealed.npz')
 y=judge('y');old=judge('old');hits=judge('contact')
 ids=judge('seed');assert len(np.unique(ids))==192
 assert np.allclose(judge('scale'),[1.42,1.,-.52])
 z=points(y);p0=points(old);target=z[:,:,-1]
 moved=dist(p0[:,None],target);cost=dist(z[:,:,:8],target[:,:,None])
 acts=g['actions'];a=np.arange(192)[:,None,None,None];b=np.arange(3)[None,None,:,None]
 err=cost[a,b,acts];assert err.shape==(192,2,3,7)
 W=boot_w(192,6000).astype('d')
 def stats(x,mask=None):
  if mask is None:mask=np.ones_like(x,bool)
  n=mask.reshape(192,-1).sum(1)
  v=(x*mask).reshape(192,-1).sum(1)
  den=W@n;f=den>0
  return [v.sum()/n.sum(),*np.percentile((W@v)[f]/den[f],[2.5,97.5])]
 rows=[];detail=[]
 # Response descriptions used here only for post-hoc human semantic audit. Never used to fit policy.
 for s,style in enumerate(['white','checks']):
  requested=np.array([3,1,2]);wrong=np.array([2,3,3])
  for j in range(3):
   for i in range(192):
    row=dict(seed=ids[i],style=style,domain=j,motion=moved[i,j],auto=g['auto'][s,j])
    for l in range(7):row.update({f'a{l}':acts[i,s,j,l],f'e{l}':err[i,s,j,l]})
    detail.append(row)
  for tag,J in [('boost',[0]),('same',[1]),('return',[2]),('changed',[0,2])]:
   J=np.array(J);e=err[:,s,J];base=e[:,:,0]
   def pick(op):return e[:,np.arange(len(J)),op[J]]
   for group,mask in [('all',moved[:,J]>=0),('moved',moved[:,J]>=5)]:
    for name,x in [('null',base),('feedback',pick(g['auto'][s])),('literal',pick(requested)),('wrong',pick(wrong)),('wrong_site',pick(requested+3)),('best_available',cost[:,J].min(-1))]:
     r=dict(style=style,env=tag,pool=group,method=name,n=int(mask.sum()))
     for v,key in [(x,'error'),(base-x,'gain'),(1.*(x<=5),'hit5'),(1.*(x<=5)-1.*(base<=5),'hitgain')]:r.update(interval(stats(v,mask),key))
     rows.append(r)
     if group=='all'and (s==0 and (name in ['feedback','null','literal']or tag=='changed')or s and tag=='changed'):
      print(style,tag,name,*[round(r[k],3)for k in ['error','gain','gain_lo','gain_hi','hit5']])
 write(root/'physical.csv',rows);write(root/'tasks.csv',detail)
 # Independent truth interpretation of candidate outcomes: compare all variants for identical initial commands.
 touch=hits[:,:,0:8,0];assert np.array_equal(touch,touch[:,[0]*3])
 on=touch[:,0]
 dur=hits[:,:,:8,1:].sum(-1)
 displacement=np.linalg.norm(center(y[:,:,:8])-center(old)[:,None,None],axis=-1)
 turn=np.abs(np.angle(np.exp(1j*(y[:,:,:8,4]-old[:,None,None,4]))))
 vals=[]
 for j,k,label in [(1,2,'duration'),(0,1,'translation'),(0,1,'turn')]:
  q={'duration':dur,'translation':displacement,'turn':turn}[label]
  d=q[:,j]-q[:,k]
  row=dict(test=label,n=on.sum(),first=q[:,j][on].mean(),second=q[:,k][on].mean(),**interval(stats(d,on),'delta'))
  print(row);vals.append(row)
 write(root/'meaning.csv',vals)
 # Test readout from unmodified native propositions against actual normal response. Within scene pairs only.
 readin=readpart('before',24,216);out=[]
 for s in range(2):
  for col,(name,y0)in enumerate([('持续',dur[:,1]),('短暂',-dur[:,1]),('平移',displacement[:,1]),('偏转',turn[:,1])]):
   i,j=np.triu_indices(8,1);d=y0[:,i]-y0[:,j];mask=on[:,i]&on[:,j]&(abs(d)>1e-5)
   v=readin[:,s,:,col];vote=(v[:,i]-v[:,j])*d
   item=dict(table=s,name=name,n=mask.sum(),scenes=mask.any(1).sum(),**interval(stats((vote>0)+.5*(vote==0),mask),'agree'));print(item);out.append(item)
 write(root/'reader.csv',out)
 print('READBACK',g['change'][0])
if __name__=='__main__':main()
