from le_score import points,dist
from stats36 import *
root=Path('field/task')
def data():
 a=[dict(np.load(root/f'score_{k}.npz'))for k in range(0,128,8)]
 g={k:np.concatenate([b[k]for b in a])for k in a[0]}
 opt={k:v.argmin(-1)for k,v in np.load(root/'decisions.npz').items()}
 return g,opt
W=boot_w(128,6000)
def score(err,ref,raw,valid,extra={}):
 w=W
 den=np.einsum('ij,j->i',w,valid.sum(1))
 def stats(x,k):
  return interval([x[valid].mean(),*np.percentile((np.einsum('ij,j->i',w,(valid*x).sum(1)))/den,[2.5,97.5])],k)
 h=lambda x:(x<=10)*100.
 r={'n':valid.sum(),'hits':((err<=10)&valid).sum()}
 for k,x in dict(err=err,pct=h(err),penalty=err-ref,drop=h(ref)-h(err),gain=raw-err,extra_pp=h(err)-h(raw),**extra).items():
  r.update(stats(x,k))
 r['retained']=int(r['penalty_hi']<1 and r['drop_hi']<5)
 return r
def main():
 g,opt=data()
 t=points(g['y']);end=points(g['end'])
 moved=dist(t,points(g['s'])[:,None])
 er={k:dist(t,end[np.arange(128)[:,None],a])for k,a in opt.items()}
 rows=[];base=er['white_source_plain']
 for pool,valid in [('moved',moved>=5),('all',moved>=0)]:
  for k,x in er.items():
   style,condition,method=k.split('_')
   raw=er[style+'_'+condition+'_plain']
   r=score(x,base,raw,valid,{'same_action_pct':100.*(opt[k]==opt['white_source_plain'])})
   rows.append(dict(pool=pool,style=style,goal=condition,method=method,**r))
   if pool=='moved'and condition=='source':print('%8s %10s %3d %5.2f %5.1f %6.2f %5.1f %d'%(style,method,r['n'],r['err'],r['pct'],r['penalty_hi'],r['drop_hi'],r['retained']))
 write('field/background.csv',rows)
 write('field/bg_tasks.csv',(dict(seed=g['seed'][i],task=j,moved=moved[i,j],**{k:x[i,j]for k,x in er.items()})for i,j in np.ndindex(moved.shape)))
if __name__=='__main__':main()

