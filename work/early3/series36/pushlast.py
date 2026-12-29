from pushscenes import *
e=Record();j0=3;start=time.perf_counter()
for j in range(0,1024,16):
 dest=Path('data/push')/f'{j0}_{j:04d}.npz'
 if dest.exists():continue
 result=[scene(e,i,j0)for i in range(j,j+16)]
 batch={k:np.stack([r[k]for r in result])for k in result[0]}
 out=dest.with_suffix('.tmp.npz')
 np.savez_compressed(out,**batch);os.replace(out,dest)
 if j%128==0:print(j,time.perf_counter()-start,flush=True)


