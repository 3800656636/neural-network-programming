from le_scene import *
e=Record();root=Path('field/task')
for k in range(0,128,8):
 g=np.load(root/f'score_{k}.npz');pictures=[]
 for s,seed,ys in zip(g['s'],g['seed'],g['y']):
  for target in ys:
   alt=target.copy();alt[:2]=s[:2];alt[-2:]=0.
   start(e,seed,alt)
   assert np.allclose(e._get_obs()[2:5],target[2:5],atol=1.e-6)
   pictures.append(e.render().copy())
 np.savez_compressed(root/f'repark_{k}.npz',rgb=pictures)
