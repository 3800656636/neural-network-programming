# Fresh judge per frozen sensor. No orientations or motion names are stored on the input side.
from anondata import seeds
import numpy as np
for s in seeds:
 z=np.load(f'data/vault_{s}.npz')
 g=np.random.default_rng(720015+s)
 w=z['movement'];key=g.integers(len(w),size=4096);x=g.uniform(-45,45,(len(key),2))
 prev=x-w[key];obs=np.stack([prev,x],1)@z['axes']+z['shift']
 obs+=g.normal(0,.011,obs.shape)
 np.save(f'data/fresh_{s}.npy',obs.astype('f'))
 np.save(f'data/answer_{s}.npy',key)

