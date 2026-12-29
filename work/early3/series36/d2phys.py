from localstate import *
import scipy.linalg
ks=[1,2,4,6,8,10,12,14,16,20,24,32,40,48]
def cfg(m):
 # Build a fixed linear constraint basis without using test inputs.
 M=m.M[[1,2,5,6]].double()
 U=torch.linalg.svd(M.permute(1,0,2).reshape(48,-1))[0][:,:4]
 tr,p,v=testset('trainD',m.seed)
 J=m.jac(tr[:2048]).double().mean(0)
 return torch.cat([m.W.double(),m.C.double()*10, U*2,J.T*2],1)
def orderings(m,B):
 piv=scipy.linalg.qr(cpu(B.T),mode='economic',pivoting=True)[2]
 piv=list(piv[:16]);piv+= [i for i in B.norm(dim=1).argsort(descending=True).tolist() if i not in piv]
 return {'fixed':torch.arange(48).expand(4,48),'random':torch.rand(4,48,generator=cg(m.seed+4638)).argsort(1),'importance':m.D.abs().argsort(1,descending=True),'pivot':T(piv).long().expand(4,48)}
def fitrows(order,k,B,truncate=False,D=None):
 D0=torch.zeros(4,48,dtype=torch.float64)
 for i,ix in enumerate(order[:,:k]):
  if truncate:D0[i,ix]=D[i,ix].double()
  else:
   V=B[ix]
   D0[i,ix]=torch.linalg.solve(V@V.T+torch.eye(k)*.0001,V[:,i])
 return D0.float()
def data(tag,s):
 h,p,v=testset(tag,s);n=len(h);m=Frozen(s);m.seed=s
 A=sample_order(n,462601 if tag=='physical' else 465063)
 mask=F.one_hot(A[:,0],4).bool()
 order=sample_order(n,465888)
 turns=commands(n,465098,16)
 z=m.read(h)
 x=m.write(h,cache=z,protect=True)
 return m,x,p,v,z,mask,order,turns
def solve(tag,s,choices=None):
 m,x,p,v,z,mask,order,turns=data(tag,s)
 B=cfg(m);seq=orderings(m,B)
 rows=[];trace={}
 def test(method,k,h1):
  er=evaluate(m,x,h1,z,(p>0)^mask,v,mask,order,turns)
  charge=(h1-x).abs()
  rows.append(dict(seed=s,method=method,k=k,actual=float((charge>1.e-6).float().sum(1).mean()),norm=float(charge.norm(dim=1).mean()),**report(er)))
  trace[f'{s}_{method}_{k}']=er
 if not choices:
  test('D1',48,m.write(x,torch.where(mask,-z,z),protect=True))
  test('none',0,x)
 delta=-2*mask.float()*z
 for method in ['fixed','random','importance','pivot','truncate']:
  for k in ks:
   if choices and (method,k) not in choices:continue
   D0=fitrows(seq[method if method!='truncate' else 'importance'],k,B,method=='truncate',m.D)
   h1=x+delta@D0
   assert int(((h1-x)!=0).sum(1).max())<=k
   test(method,k,h1)
 return rows,trace
def summarize(tag,choices=None):
 rows=[];trace={}
 for s in S:
  a,x=solve(tag,s,choices);rows.extend(a);trace.update(x);print(s,tag,flush=True)
 dump(f'summary/D2_{tag}_seed.csv',rows);atomicnp(f'raw/D2_{tag}.npz',**trace)
 g=grouped(rows,['method','k'],list(rows[0].keys())[3:]);dump(f'summary/D2_{tag}.csv',g)
 for r in g:
  if r['method']=='pivot' or r['k'] in (0,16,48):print(r['method'],r['k'],np.round([r[k] for k in ['p','complete','side','cache','velP95']],4))
 return g
if __name__=='__main__':
 g=summarize('physical')
 # Confirm the first passing budget and its immediate neighbour, plus the dense reference, on independent samples.
 selected=[]
 for m in ['pivot','importance','random','fixed','truncate']:
  options=[r['k'] for r in g if r['method']==m and r['complete']>=.95]
  k=min(options) if options else 48
  selected.extend([(m,k),(m,ks[max(0,ks.index(k)-1)]),(m,48)])
 summarize('holdD',selected)

