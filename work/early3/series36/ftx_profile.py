from sr_lock import *
def main():
 rows=[]
 for style in range(2):
  p=readpart('parent',24,216)[:,style].reshape(-1,8,5,64)
  local=readpart('local',24,216)[:,style].reshape(-1,8,5,64)>=0
  scores=readpart('before',24,216)[:,style]
  print('style',style,'action contrast std',scores.std(1).mean(0).round(3))
  if style==0:white=p
  for j in range(5):
   ix=p[:,:,j];a=np.bincount(ix.ravel(),minlength=128)/ix.size
   r=dict(style=style,tick=j+1,active=(a>0).sum(),effective=np.exp(-(a*np.log(a+1e-20)).sum()),interaction_pct=100*local[:,:,j].mean(),same_as_white_pct=100*(ix==white[:,:,j]).mean(),action_disagreement_pct=100*(ix!=np.roll(ix,1,1)).mean())
   print(j+1,*[round(float(s),2)for s in list(r.values())[2:]])
   rows.append(r)
 write('flowtransfer/old_chart.csv',rows)
if __name__=='__main__':main()
