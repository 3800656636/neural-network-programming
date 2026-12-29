from stats36 import *
def compute(lang):
 f=Path(f'raw/H_chain_{lang}.npz')
 if not f.exists():return [],[]
 a=np.load(f);c=a['plans'];P=a['table'];d=a['digit'];n=len(c)
 original=np.tile(np.arange(6),(n,1))
 def openpred(p):
  hits=p[:,:,1,None]==d[None,None]
  return np.where(hits.any(2),hits.argmax(2),6)
 catalog={'symbolic':np.stack([P,d[P]],-1),'identity':np.stack([np.tile(np.arange(6),(720,1)),d[np.tile(np.arange(6),(720,1))]],-1)}
 for k in ['V','KV','K','text']:catalog[k]=a[k]
 rows=[];deltas=[]
 for k,v in catalog.items():
  sizes=len(v);op=openpred(v)
  rows.append(dict(lang=lang,count=sizes,source='allPrimitives',method=k,length=1,whole=(v[:,:,0]==P).all(1).mean(),item=(v[:,:,0]==P).mean(),openWhole=(op==P).all(1).mean(),openItem=(op==P).mean(),validOpen=(op<6).mean(),cachebytes=int(a['cachebytes'])))
 def save(k,m,h,t,s,valid,old=True):
  if m in (2,4):count=256
  else:count=len(t)
  whole=(h==t).all(1);measure=(h==t)
  openok=(s==t).all(1)
  row=dict(lang=lang,count=len(h),source='test',method=k,length=m,whole=whole.mean(),item=measure.mean(),openWhole=openok.mean(),openItem=(s==t).mean(),validOpen=valid.mean())
  if len(h)>=256:
   row.update(first256=whole[:256].mean(),first256item=measure[:256].mean(),first256open=openok[:256].mean())
   if m in (2,4)and k!='atOnce':
    once=a[f'atOnce{m}'];gold=t[:256]
    v=(whole[:256].astype(float)-(once[:,:,0]==gold).all(1))
    w=boot_w(256,2000,327850)
    deltas.append(dict(lang=lang,method=k,length=m,delta=v.mean(),lo=np.percentile(w@v/256,2.5),hi=np.percentile(w@v/256,97.5)))
  rows.append(row)
 for k,v in catalog.items():
  h=original.copy();t=h.copy();s=h.copy();strict=np.ones_like(h,bool);complete=np.ones_like(h,bool);z=[];zo=[]
  op=openpred(v)
  lookup=np.pad(op,[(0,0),(0,1)],constant_values=6)
  for j in range(32):
   q=c[:,j,None];t=P[q,t]
   z.append(v[q,h][:64]);h=v[:,:,0][q,h];s=lookup[q,s]
   strict&=h==t;complete&=s==t
   if j+1 in [1,2,4,8,16,32]:
    save(k,j+1,h,t,s,s<6);rows[-1].update(through= strict.all(1).mean(),throughOpen=complete.all(1).mean())
   if k=='V'and j+1 in (2,4):
    w=a[f'atOnce{j+1}'];o=openpred(w);save('atOnce',j+1,w[:,:,0],t[:len(w)],o,o<6)
  if k=='V':
   simulated=np.stack(z[:8],axis=1);served=a['served']
   assert simulated.shape==served.shape
   ok=(simulated==served)
   p=a['served'][:,:, :,0]
   t=original[:64];every=[]
   for j in range(8):t=P[c[:64,j,None],t];every.append((p[:,j]==t).all(1))
   print(lang,'confirmed',ok[:,:,:,0].mean(),ok[:,:,:,1].mean(),np.stack(every).all(0).mean())
   write(f'summary/H_chain_verify_{lang}.csv',[dict(stage=j+1,match=ok[:,j,:,0].mean(),matchTop=ok[:,j,:,1].mean(),whole=every[j].mean(),correctThrough=np.stack(every[:j+1]).all(0).mean())for j in range(8)])
 print(lang,[(r['method'],r['length'],round(r['whole'],3),round(r['openWhole'],3))for r in rows if r['source']=='allPrimitives' or r['method'] in ['V','atOnce']])
 return rows,deltas
if __name__=='__main__':
 a,b=compute('en');c,d=compute('zh')
 write('summary/H_chain.csv',a+c);write('summary/H_chain_pairs.csv',b+d)

