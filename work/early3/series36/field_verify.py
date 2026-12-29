from field_score import *
def main():
 g,opt=data()
 t=points(g['y']);end=points(g['end'])
 moved=dist(t,points(g['s'])[:,None]);v=moved>=5
 print('scenes',v.any(1).sum(),'still',np.mean(moved[v]<=10))
 obj={k:dist(t,end[np.arange(128)[:,None],a.argmin(-1)])for k,a in np.load(root/'object.npz').items()}
 rows=[]
 for k,x in obj.items():
  style,method,metric=k.split('_')
  r=score(x,obj['white_plain_'+metric],obj[style+'_plain_'+metric],v,dict(stable_gain_pp=((x<=10)*1.-(obj[style+'_'+method+'_original']<=10))*100))
  rows.append(dict(style=style,method=method,metric=metric,**r))
  if style in ['white','checks']or method=='patch2':print(k,round(r['err'],2),round(r['pct'],2),round(r['stable_gain_pp'],2))
 write('field/object.csv',rows)
 runs=np.load('field/arm_raw.npz')
 tr=runs['tr'];p=tr[...,-1,:]
 y=np.zeros((*p.shape[:-1],5))
 y[...,2:4]=(p[...,3:5]-[.466,0])*1000+256;y[...,4]=p[...,5]
 o=points(y);e=dist(o,t[:,:,None,None])
 opt.update({k:v.argmin(-1)for k,v in np.load(root/'object.npz').items()})
 assert np.array_equal(runs['actions'],np.stack([opt[k]for k in runs['conditions']],-1))
 r=e[:,:,2,2];base=e[:,:,0,0]
 rr=[]
 for a,b,title in [(1,1,'copy_both'),(1,2,'map_only'),(2,1,'vision_only'),(3,3,'template_ik'),(0,0,'source')]:
  raw=e[:,:,a,b]
  z=score(r,base,raw,v)
  print(title,*[round(z[k],3)for k in ['extra_pp','extra_pp_lo','extra_pp_hi','gain','gain_lo','gain_hi']])
  rr.append(dict(vs=title,**z))
 write('field/combined.csv',rr)
 paired=[]
 for subset,valid in [('main',v),('strict',moved>10),('all',moved>=0)]:
  for a,b,c,d,lab in [(2,2,1,1,'joint_vs_copy'),(2,2,3,3,'joint_vs_classic'),(2,2,0,0,'joint_vs_source'),(0,2,0,1,'arm_map_vs_copy'),(6,2,5,1,'object_vs_copy'),(6,2,4,0,'object_vs_source'),(6,2,7,3,'object_vs_classic'),(6,2,8,2,'object_vs_no_metric')]:
   left=e[:,:,a,b];right=e[:,:,c,d]
   row=score(left,right,right,valid)
   paired.append(dict(subset=subset,contrast=lab,baseline_pct=(right[valid]<=10).mean()*100,**row))
   if subset=='main' or subset=='strict' and lab=='joint_vs_copy':print(subset,lab,*[round(x,2)for x in [row['n'],row['pct'],paired[-1]['baseline_pct'],row['extra_pp'],row['extra_pp_lo'],row['extra_pp_hi']]])
 write('field/paired.csv',paired)
 for k in [1,2,3]:
  d=dist(o[:,:,0,k],o[:,:,0,0])
  print('repro',k, np.round([d[v].mean(),np.median(d[v]),np.percentile(d[v],95),d[v].max(),(d[v]<1).mean()],4))
if __name__=='__main__':main()


