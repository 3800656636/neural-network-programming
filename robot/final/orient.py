"""Second orientation, designed after the initial polarity error was seen.
Freeze before separate episodes or transfer. Push labels only through the development log."""
from holding import *
@torch.no_grad()
def orient(name='cup'):
 m=getnet('tri');rule=loadrule(name)
 x,ids=traces(name,'fit');p,h,g,s=pre=collect(m,x[:,:3]);o=collect(m,x[:,4:]);v=scores(pre,rule)
 # Which group changes more in absolute native content after releasing versus holding?
 # Compare within-trajectory response, not the occupancy of the final group.
 dist=(o[1]-h).square().mean((1,2,3)).sqrt().cpu().numpy()
 y=(v['mode']>0).cpu().numpy()
 rng=np.random.default_rng(589)
 mds=[float(np.median(dist[y==b])) for b in (0,1)]
 xs=[np.median(rng.choice(dist[y==b],(3000,sum(y==b))),1)for b in (0,1)]
 lo,hi=np.quantile(xs[1]-xs[0],[.025,.975])
 res=dict(medians=mds,gap=[float(lo),float(hi)],sign=1 if mds[1]>mds[0] else -1,originally_named='held_when_positive',calibrated_sign=-1,rule=rule['gate'],primary='native_gate_fixed_half',secondary='release_shift')
 print(res);save(M/f'orientation_{name}.json',res)
if __name__=='__main__':orient(*sys.argv[1:])
