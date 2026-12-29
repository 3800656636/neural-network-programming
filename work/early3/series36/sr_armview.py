from pushscenes import *
e=Record()
root=Path('semredo')
for m in range(2):
 k=m*8
 states=np.load(root/'judge'/f'arms{k}.npz')['end'][:,m]
 seeds=np.load(root/'judge'/f'y{k}.npz')['seed']
 views=[]
 for initial,z in zip(seeds,states):
  e.reset(seed=int(initial))
  for s in z:
   e.agent.position=tuple(s[:2]);e.block.angle=s[4];e.block.position=tuple(s[2:4])
   assert np.allclose(e._get_obs()[:4],s[:4])
   views.append(e.render().copy())
 np.savez_compressed(root/'input'/f'armview{m}.npz',view=np.array(views).reshape(8,8,224,224,3))
