from arm import *
import sys
for key in sys.argv[1:]:
 a=read(R/f'aim_{key}.json')
 def cfg(w):
  x,y=a['0']['shift'],a['1']['shift']
  return {'shift':{i:(np.array(x[i])*w[0]+np.array(y[i])*w[1]).clip(-.026,.026).tolist()for i in x}}
 configs={'external':cfg([.8,0.]),'both':cfg([.5,.35])}
 save(R/f'single1_{key}.json',trial(key,configs))
