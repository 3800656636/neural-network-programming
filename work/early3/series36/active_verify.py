# Execute actual chosen instructions on all 96 starting states, independent of the search cache.
from library import *
import synth
from relate import agg
def run():
 x,y,gt,truth=synth.case();src=np.load('raw/F3_active64.npz')
 rows=[];audit={}
 for s in S:
  net=load_machine(s)
  for mode in ['qwen_beam','numeric_beam','shuffled_beam']:
   q=src[f'{mode}_{s}_chosen']
   for b in [0,2,5]:
    selected=q[:,b];good=selected[:,0]<255
    assert len(selected)==512
    preds=np.full((len(selected),96),255,np.uint8)
    items=np.where(good)[0]
    for at in range(0,len(items),32):
     i=items[at:at+32];cmd=np.repeat(makecode(selected[i]),96,axis=0)
     st=np.tile(A.astype(int),len(i));pred=rollout(net,st,cmd)
     preds[i]=pred[-1,:,0].reshape(len(i),96)
    res=(preds==gt).all(1)
    assert np.array_equal(res,src[f'{mode}_{s}_stats'][:,b,3].astype(bool))
    audit[f'{mode}_{s}_{b}']=preds
    rows.append(dict(mode=mode,seed=s,feedback=b,targets=len(q),issued=int(good.sum()),correct=int(res.sum()),exact=res.mean(),givenIssued=res.sum()/good.sum(),allIfRejectedFail=float((preds==gt).mean())))
    print(mode,s,b,res.mean(),flush=True)
 atomicnp('raw/F3_direct64.npz',**audit)
 dump('summary/F3_direct64_seed.csv',rows)
 dump('summary/F3_direct64.csv',agg(rows,['mode','feedback'],list(rows[0])[3:]))
if __name__=='__main__':run()

