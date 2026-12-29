from lx_grade import *
def main():
 v=np.load(o/'fresh.npz');a=v['a'];r=np.arange(256)
 def data(key):return np.concatenate([np.load(o/'fresh'/f'j{k}.npz')[key]for k in range(1000,1256,8)])
 assert set(data('seed'))==set(range(173105000,173105256))
 old=data('old');y=data('y');ct=data('contact')[:,:16]
 p=points(y);e=dist(p[:,:16],p[:,16:]);m=np.linalg.norm(center(y[:,:16])-center(old)[:,None],axis=-1)
 cost={name:e[r,act]for name,act in zip(v['keys'].tolist(),v['cost'].argmin(-1).T)}
 hits={name:1.*(x<=5) for name,x in cost.items()};rows=[]
 for name,x in hits.items():
  row=dict(method=name,hits=int(x.sum()),rate=x.mean(),err=cost[name].mean())
  for ref in ['base','env0','none','old7']:
   row.update(interval(ci(100*(x-hits[ref])),ref));row.update(interval(ci(cost[ref]-cost[name]),ref+'_err'))
  rows.append(row)
  print(name,row['hits'],*[round(row[t],3)for t in ['rate','err','base','base_lo','base_hi','none','old7']])
 write(o/'confirm.csv',rows)
 n=ct[:,:,:3].sum(-1);l=ct[:,:,3:].sum(-1)
 goals={7:(n>0)&(l>0),8:(n>0)&(l==0),11:(n>0)&(m>=15),14:n>l}
 angle=np.arctan2(a[:,:,1],a[:,:,0]);theta=np.angle(np.exp(1j*angle).mean(1))
 rel=np.angle(np.exp(1j*(angle-theta[:,None])))
 ranks=np.searchsorted([-1.9,-.94,-.42,0,.42,.94,1.9],rel)*2+(np.linalg.norm(a,axis=-1)>.2)
 assert np.all(np.sort(ranks,axis=1)==np.arange(16))
 rows=[];b=W.astype('f')
 for s in [0,1]:
  for i,j in zip(goals,[8,7,12,15]):
   g=goals[i];val=g[r[:,None],ranks.argsort(1)];ix=ranks[r,v['cmd'][:,s,i]]
   actual=val[r,ix]*1.;wrong=g[r,v['cmd'][:,s,j]]*1.
   shuffled=(val[:,ix].sum(1)-actual)/255
   freq=b@np.eye(16,dtype='f')[ix]
   reps=(b@actual-(b*(freq@val.astype('f').T)).sum(1)/256)/255
   row=dict(style=s,name=names[i],n=int(actual.sum()),rate=actual.mean(),wrong=wrong.mean(),uniform=g.mean(),shuffle=shuffled.mean(),
    **interval(ci(actual-wrong),'vs_wrong'),**interval(ci(actual-g.mean(1)),'vs_random'),**interval([actual.mean()-shuffled.mean(),*np.percentile(reps,[2.5,97.5])],'diff'))
   rows.append(row);print(s,names[i],*[round(row[t]*100,1)for t in ['rate','wrong','uniform','shuffle','diff','diff_lo','diff_hi']])
 write(o/'confirm_cmd.csv',rows)
if __name__=='__main__':main()

