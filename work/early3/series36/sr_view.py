from sr_score import *
out=Path('../../../outputs/原生命题重做');out.mkdir(parents=True,exist_ok=True)
def build():
 s=np.load(root/'sealed.npz');ad=readpart('address',24,216)[:,0];mag=readpart('magnitude',24,216)[:,0]
 local=readpart('local',24,216)[:,0];parent=readpart('parent',24,216)[:,0]
 y=judge('y');v=points(y);d=dist(v[:,:,:8],v[:,:,-1,None]);ids=judge('seed')
 codes=np.load(root/'isolate.npz')['anchors']
 examples=[];rows=[]
 for i in range(192):
  for j in (0,2):
   word=s['auto'][0,j];w=word-1
   a=s['actions'][i,0,j];sel=a[word];writes=[]
   for ix,norm in zip(ad[i,sel,w],mag[i,sel,w]):
    t,p=divmod(int(ix),64);q=int(local[i,sel,ix]);c=int(parent[i,sel,ix])
    writes.append([t+1,p,c,q,float(norm),int(q in codes[w])])
    rows.append(dict(seed=ids[i],domain=j,word=s['words'][w],chosen=sel,tick=t+1,slot=p,parent=c,local=q,anchor=int(q in codes[w]),delta_norm=norm,error=d[i,j,sel]))
   examples.append(dict(seed=int(ids[i]),j=j,word=str(s['words'][w]),actions=a.tolist(),errors=d[i,j].tolist(),poses=y[i,j,:,2:5].tolist(),writes=writes))
 write(out/'逐条写入.csv',rows)
 html=(root/'viewer.html').read_text(encoding='utf-8-sig')
 (out/'命题写入查看器.html').write_text(html.replace('DATA_HERE',json.dumps(examples,ensure_ascii=False)),encoding='utf8')
if __name__=='__main__':build()
