from ftx_eval import *
def main():
 R=bank('diag',p='c').reshape(192,8,2,2,2);mask=np.ones(192,bool)
 old=readpart('address',24,216)[:,0][:,:,[2,1]]
 raw=readpart('address',24,216)[:,1][:,:,[2,1]]
 got=bank('addr').reshape(192,8,2,12)
 def overlap(x,y):
  return (x[...,None]==y[...,None,:]).any(-1).mean(-1)
 np.testing.assert_allclose(overlap(got,old),R[:,:,:,1,0],atol=1.e-6)
 np.testing.assert_allclose(overlap(raw,old),R[:,:,:,0,0],atol=1.e-6)
 res=[]
 for k,word in enumerate(['push','brief']):
  row=dict(word=word)
  for key,v in [('raw',overlap(raw,old)),('flow',overlap(got,old)),('scene_shuffle',overlap(got,np.roll(old,37,0))),('action_shuffle',overlap(got,np.roll(old,1,1))),('cos_raw',R[:,:,:,0,1]),('cos_flow',R[:,:,:,1,1])]:
   row.update(stat(v[:,:,k].mean(1),mask,key))
  res.append(row)
  print(word, [round(row[t],4)for t in ['raw','flow','scene_shuffle','action_shuffle','cos_raw','cos_flow']])
 write(o/'address.csv',res)
 qs=[];cmp=[]
 for tag in ['e','b','c']:
  x=bank('cost',p=tag)
  names=np.load(o/f'{tag}24.npz')['names'].tolist()
  opt=x.argmin(3)
  for j,name in enumerate(names):
   for d in range(2):
    qs.append(dict(tag=tag,name=name,cmd=d,same=int((opt[:,d,: ,j].std(1)==0).sum())))
  tab=read(o/(tag+'_task.csv'))
  for t,u in {'e':[('flow','wrongword'),('flow','shuffled')],'b':[('flow_offset','offset_wrong'),('flow_offset','offset')],'c':[('transport','wrong'),('transport','literal')]}[tag]:
   diff=np.array([float(a[u])-float(a[t])for a in tab]).reshape(192,2)
   cmp.append(dict(stage=tag,method=t,vs=u,**stat(diff,np.ones_like(diff,bool),'saved')))
 print('white',np.sum(np.load(root/'sealed.npz')['actions'][:,0,:,0].std(1)==0))
 write(o/'goal_check.csv',qs);write(o/'contrasts.csv',cmp)
if __name__=='__main__':main()
