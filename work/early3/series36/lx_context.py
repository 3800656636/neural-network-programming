from lx_grade import *
# Preserve each command's action preferences in a frame aligned to the candidate set.
# Average over the other 255 scenes' selected action ranks, not the evaluation outcome.
def main():
 _,_,_,g,_=load_all();a=np.load(o/'actions.npz')['a'][:,:,-1]
 angle=np.arctan2(a[:,:,1],a[:,:,0])
 theta=np.angle(np.exp(1j*angle).mean(1))
 rel=np.angle(np.exp(1j*(angle-theta[:,None])))
 mag=np.linalg.norm(a,axis=-1)
 ranks=np.searchsorted([-1.9,-.94,-.42,0,.42,.94,1.9],rel)*2+(mag>.2)
 assert np.all(np.sort(ranks,axis=1)==np.arange(16))
 r=np.arange(len(g));out=[];book=read(o/'lexicon.csv')
 for s in [0,1]:
  rd=np.load(o/f'scores{s}.npz')['score'][128:].argmax(1)
  commands=np.load(o/f'exec{s}.npz')['action']
  for i,name in enumerate(names[:21]):
   goal=g[:,:,i];val=goal[r[:,None],ranks.argsort(1)]
   bl=book[25*s+i]
   for mode,acts in [('read',rd),('write',commands)]:
    ix=ranks[r,acts[:,i]];actual=val[r,ix]*1.
    matrix=val[:,ix]*1.;ctrl=(matrix.sum(1)-actual)/(len(r)-1)
    d=actual.mean()-ctrl.mean()
    # Paired bootstrap over scenes, recomputing the control distribution.
    b=W.astype('f');m=matrix.astype('f');freq=b@np.eye(16,dtype='f')[ix]
    replicates=(b@actual-(b*(freq@val.astype('f').T)).sum(1)/len(r))/(len(r)-1)
    lo,hi=np.percentile(replicates,[2.5,97.5])
    row=dict(s=s,name=name,method=mode,actual=actual.mean(),shuffled=ctrl.mean(),diff=d,lo=lo,hi=hi)
    out.append(row);bl[('读' if mode=='read' else '写')+'跨场景沿用动作']=f'{ctrl.mean()*100:.1f}%'
    if s==0 and i in [2,7,8,10,11,12,13,14,15]:print(name,mode,*[round(v*100,1)for v in [actual.mean(),ctrl.mean(),d,lo,hi]])
 write(o/'context.csv',out);write(o/'lexicon.csv',book)
if __name__=='__main__':main()

