from sr_score import *
def main():
 g=np.load(root/'isolate.npz')
 x=np.load(root/'sealed.npz')
 ids=np.arange(192);W=boot_w(192,6000)
 y=judge('y')
 cost=dist(points(y[:,:,:8]),points(y[:,:,-1])[:,:,None])
 rows=[]
 for a,j in enumerate([0,2]):
  k=x['auto'][0,j];base=cost[ids,j,x['actions'][:,0,j,0]];full=cost[ids,j,x['actions'][:,0,j,k]]
  e=g['energy'][:,a].sum((0,1))
  ratio=e/e[0]
  print('env',j,'energy',ratio,'natural',g['natural'][:,a].mean(0)/320)
  for l,kind in enumerate(['only_parent','no_parent','only_anchor','no_anchor']):
   z=cost[ids,j,g['cost'][:,a,l].argmin(-1)]
   v=bootmat(np.stack([base-z,z-full],1),W)
   r=dict(domain=j,kind=kind,error=z.mean(),full=full.mean(),unwritten=base.mean(),retained_energy=ratio[l//2+1]if l%2==0 else 1-ratio[l//2+1],**interval(v[:,0],'gain'),**interval(v[:,1],'gap'))
   rows.append(r)
   print(kind,' '.join('%.3f'%r[key]for key in ['error','gain','gap','gap_lo','gap_hi']))
 write(root/'isolate.csv',rows)
 xx=g['namescore'];hit=judge('contact')[:,1,:8]
 d=np.linalg.norm(center(y[:,1,:8])-center(judge('old'))[:,None],axis=-1)
 rows=[]
 for j,t in enumerate([hit[:,:,1:].sum(-1),-hit[:,:,1:].sum(-1),d]):
  u,v=np.triu_indices(8,1)
  valid=hit[:,u,0]&hit[:,v,0]&(abs(t[:,u]-t[:,v])>1e-5)
  dif=(xx[:,u,j]-xx[:,v,j])*(t[:,u]-t[:,v])
  r=dict(word=j,agree=((dif>0)+.5*(dif==0))[valid].mean(),tie=(dif==0)[valid].mean(),count=valid.sum())
  print('graph',r);rows.append(r)
 write(root/'direct.csv',rows)
if __name__=='__main__':main()
