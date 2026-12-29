from stats36 import *
o=Path('flowtransfer')
def get(k,name):
 return np.load(o/f'd{k}.npz')[name]
def rms(x):return np.sqrt((x**2).mean())
def corr(a,b):return (a*b).mean()/rms(a)/rms(b)
def main():
 rows=[]
 for t in range(5):
  x=np.concatenate([get(k,'v')[:,:,t]for k in range(24,216,8)],1)
  m=x.mean(1,keepdims=True)
  d=x-m
  h=x.reshape(2,-1,8,64,120)
  r=h-h.mean(2,keepdims=True)
  a=x.std(1);b=np.sqrt((r*r).mean((1,2)))
  row=dict(tick=t+1,offset=rms(m[0]-m[1]),white_rms=rms(x[0]),checks_rms=rms(x[1]),white_contrast=rms(r[0]),checks_contrast=rms(r[1]),rawcorr=corr(*x),centeredcorr=corr(*d),controlcorr=corr(*r),sitecorr=corr(b[0]-b[0].mean(),b[1]-b[1].mean()))
  rows.append(row);print(t+1,np.round(list(row.values())[1:],4))
 write(o/'profile.csv',rows)
 for nm in ['z','pred','y']:
  x=np.concatenate([get(k,nm)for k in range(24,216,8)],1)
  print(nm,[(round(float(rms(x[s])),3),round(float(rms(x[s].std(0))),3))for s in [0,1]])
if __name__=='__main__':main()
