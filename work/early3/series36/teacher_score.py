from stats36 import *
from teach_protocol import routes,opwords,direct,aliases,speeds,token_maps
def run():
 lexical=[];ops=[];learn=[];deployment=[]
 codes=np.load('models/teacher_codes.npz')
 for s in range(6101,6109):
  true=np.load(f'data/qlecture_vault_{s}.npz')
  idx=true['pos'];t=true['truth'];vec=true['vectors']
  p=np.load(f'data/qlecture_input_{s}.npz')['policy']
  z=np.load(f'raw/teacher_exec_{s}.npz')
  v=idx.copy();law=[]
  for a in p.T:v=t[a,v];law.append(v)
  expected=np.stack(law)
  first=vec[t[:,idx]]
  deployment.append(dict(seed=s,read=(z['address']==idx).mean(),write=(np.linalg.norm(z['each']-vec[:,None],axis=-1)<=.10).mean(),baseline=(np.linalg.norm(z['native'][None]-first,axis=-1)<=.10).mean()))
  for j,k,joint,dirs,rate,mapping in token_maps():
   yy=z[f'lex_{j}_{k}_{joint}']
   lexical.append(dict(seed=s,language=('en' if j>=6 else ('self' if j==0 else ('stress'if j==5 else 'zh'))),index=j,method=k,joint=joint,direction=(dirs==np.arange(4)).mean(),speed=(rate==np.arange(2)).mean(),combo=(mapping==np.arange(8)).mean(),actual=(np.linalg.norm(yy-vec,axis=-1)<=.1).mean(),all=int(np.all(np.linalg.norm(yy-vec,axis=-1)<=.1)),executes=(np.linalg.norm(yy-vec[mapping],axis=-1)<=.1).mean(),labels=''.join(direct[a]for a in dirs)+''.join(speeds[a]for a in rate)))
  for method in routes()+['none']:
   if method!='none':
    for k in range(4):
     for style in ['free','bijective']:
      name=f'law_{method}_{k}_{style}'
      key=codes[name]
      for j in range(6):
       yy=z[name][j];target=first[j]
       instructed=np.concatenate([key[j],key[j]+4])
       good=np.linalg.norm(yy-target,axis=-1)<=.1
       ops.append(dict(seed=s,teacher=method,operator=j,version=k,source=opwords[j][k]if k<3 else 'merge',style=style,requested=''.join(direct[i]for i in t[j,:4]),written=''.join(direct[i]for i in key[j]),rule=(t[j,:4]==key[j]).mean(),actual=good.mean(),whole=int(good.all()),obey=(np.linalg.norm(yy-vec[instructed[idx]],axis=-1)<=.1).mean()))
   for mask in (['free','permuted']if method!='none'else [])+['seq_'+str(i)for i in [0,1,2,4,8,16,32]]:
    y=z[method+'__'+mask]
    e=np.linalg.norm(y-vec[expected],axis=-1)
    row=dict(seed=s,teacher=method,route=mask,first=(e[0]<=.1).mean(),all4=(e[:4]<=.1).all(0).mean(),all8=(e[:8]<=.1).all(0).mean(),all16=(e<=.1).all(0).mean(),end16=(np.linalg.norm((y-vec[expected]).sum(0),axis=-1)<=.1).mean())
    if mask.startswith('seq'):
     tab=z[method+'__adapt_'+mask.split('_')[1]]
     exact=tab==t[None,:,:4]
     row.update(edge=exact.mean(),table=exact.all(2).mean(),system=exact.all((1,2)).mean())
    learn.append(row)
 def aggregate(rows,by,keys):
  groups={}
  for r in rows:groups.setdefault(tuple(r[k]for k in by),[]).append(r)
  return [{**dict(zip(by,index)),**{k:np.mean([r[k]for r in group])for k in keys if k in group[0]},'rows':len(group)}for index,group in groups.items()]
 write('summary/H_teacher_check.csv',deployment)
 write('summary/H_alias_detail.csv',lexical)
 write('summary/H_alias.csv',aggregate(lexical,['language','method','joint'],['direction','speed','combo','actual','all','executes']))
 write('summary/H_teacher_op.csv',aggregate(ops,['teacher','operator','version','source','style','requested','written'],['rule','actual','whole','obey']))
 tally=aggregate(ops,['teacher','version','style'],['rule','actual','whole','obey'])
 write('summary/H_teacher.csv',tally)
 write('summary/H_teacher_learn_seed.csv',learn)
 write('summary/H_teacher_learn.csv',aggregate(learn,['teacher','route'],['first','all4','all8','all16','end16','edge','table','system']))
 for r in tally:
  if r['version']==3:print(r['teacher'],r['style'],np.round([r[q]for q in ('rule','whole','obey')],4))
if __name__=='__main__':run()
