from sr_score import *
def main():
 cmd=np.load(root/'readwrite.npy')
 dur=judge('contact')[:,:,:8].sum(-1)
 y=judge('y')[:,:,:8];travel=np.linalg.norm(center(y)-center(judge('old'))[:,None,None],axis=-1)
 turn=abs(np.angle(np.exp(1j*(y[...,4]-judge('old')[:,None,None,4]))))
 i=np.arange(192);rows=[]
 for s,j,k in np.ndindex(2,3,3):
  a=cmd[:,s,j,k];v=dur[i[:,None],j,a]
  gap=(v[:,0]-v[:,1]).astype(float)
  row=dict(style=s,domain=j,program=['off','feedback','wrong'][k],long=v[:,0].mean(),short=v[:,1].mean(),**interval(bootmat(gap[:,None],boot_w(len(gap),6000)).ravel(),'gap'),travel=travel[i,j,a[:,2]].mean(),angle=turn[i,j,a[:,2]].mean())
  rows.append(row)
  if s==0: print(j,k,*[round(x,3)for x in list(row.values())[3:]])
 write(root/'readwrite.csv',rows)
 cross=np.load(root/'crosslock.npz')
 x=cross['costs'].reshape(3,2,8,8,4)
 a=read(root/'arms.csv')
 rows=[]
 for g in range(4):
  for m,arm in enumerate(['Panda','KUKA']):
   c=(x[g,m]if g<3 else x[:,m]).reshape(-1,4).mean(0)
   code=c.argmin()
   r=next(y for y in a if y['arm']==arm and int(y['code'])==code and y['group']=='all')
   rows.append(dict(calibration=str(g)if g<3 else 'all',arm=arm,code=code,err=r['err'],off=r['base'],pct=r['pct'],**{'loss%d'%k:v for k,v in enumerate(c)}))
 write(root/'paired_arm.csv',rows)
if __name__=='__main__':main()

