from field_score import *
def main():
 g,opt=data();runs=np.load('field/arm_raw.npz')
 traj=runs['tr'];p=traj[...,-1,:]
 y=np.zeros((*p.shape[:-1],5))
 y[...,2:4]=(p[...,3:5]-[.466,0])*1000+256;y[...,4]=p[...,5]
 objs=points(y);t=points(g['y']);s=points(g['s'])
 movement=dist(t,s[:,None])
 err=dist(objs,t[:,:,None,None])
 reference=objs[:,:,0,0]
 rows=[]
 for pool,valid in [('moved',movement>=5),('all',movement>=0),('large',movement>=15)]:
  for j,condition in enumerate(runs['conditions']):
   for k,key in enumerate(['panda','copy','map','ik']):
    d=dist(objs[:,:,j,k],reference)
    tip=np.linalg.norm(p[:,:,j,k,:3]-p[:,:,0,0,:3],axis=-1)*1000
    active=dist(objs[:,:,j,k],s[:,None])
    r=score(err[:,:,j,k],err[:,:,0,0],err[:,:,j,1],valid,dict(block_vs_panda=d,tool_vs_panda=tip,block_move=active))
    rows.append(dict(pool=pool,vision=condition,arm=key,**r))
    if pool!='all':print(pool,condition,key,r['n'],'err %.2f pct %.1f diffT %.2f tip %.2f gain %.2f [%.2f,%.2f] drop %.2f high %.2f'%(r['err'],r['pct'],r['block_vs_panda'],r['tool_vs_panda'],r['gain'],r['gain_lo'],r['gain_hi'],r['drop'],r['drop_hi']))
 write('field/arm.csv',rows)
 write('field/arm_tasks.csv',(dict(seed=g['seed'][i],task=l,moved=movement[i,l],**{c+'_'+key:err[i,l,j,k]for j,c in enumerate(runs['conditions'])for k,key in enumerate(['panda','copy','map','ik'])})for i,l in np.ndindex(movement.shape)))
if __name__=='__main__':main()
