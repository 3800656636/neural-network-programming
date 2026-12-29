from profile_tree import *
from PIL import Image
import h5py,base64,io,csv,zipfile
out=Path('../../outputs/世界模型编程/功能发现')
out.mkdir(exist_ok=True,parents=True)
def read(n):return json.loads((root/(n+'.json')).read_text(encoding='utf8'))
def csvout(name,rows):
 with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.writer(f);w.writerows(rows)
def photos(nodes):
 with np.load(root/'combo.npz')as f:
  L=f['leaf'];idx=f['index']
 H=counts(L);imgs={}
 with h5py.File('data/combo.hdf5')as f:
  for j,r in enumerate(nodes):
   dep=r['path'].count('.');g=j-sum(K[:dep])
   # One high activity scene for illustration. The second example is from a different episode.
   ii=np.argsort(-H[:,j]);sel=[ii[0],next(i for i in ii if idx[i,0]!=idx[ii[0],0])]
   for i in sel:
    ep,t=map(int,idx[i]);frame=9+4*t;key=f'{ep} / {frame}'
    if key not in imgs:
     raw=f[f'data/demo_{ep}/obs/agentview_rgb'][frame][::-1]
     buf=io.BytesIO();Image.fromarray(raw).save(buf,'JPEG',quality=90)
     imgs[key]=base64.b64encode(buf.getvalue()).decode('ascii')
    hit=(L[i]//(180//K[dep])==g);assert hit.sum()==H[i,j]
    r.setdefault('examples',[]).append(dict(key=key,heat=hit.sum(0).tolist(),n=int(hit.sum())))
 return imgs
def pack():
 nodes=read('inventory');profiles=read('profiles');swap=read('exchange')
 A=np.load(root/'audit_single.npz')['data'][np.tile(np.arange(50)<40,2),0]
 B=np.load(root/'audit_combo.npz')['data'][:,0]
 s,t=avg(A),avg(B)
 C=np.load(root/'cuts.npz');cuts=C['cuts'].astype(float);den=C['base'].mean()
 assert list(C['paths'])==P
 sen=np.load(root/'sensitivity.npz')
 assert list(sen['paths'])==P
 rng=np.random.default_rng(4);ii=rng.integers(50,size=(2000,50))
 table=[['路径','父节点','命题数','出现窗口数','写入门均值','移除后误差上升%','错位移除误差上升%','差值百分点','差值下限','差值上限','平均命中数','平移反转敏感度','夹爪反转敏感度','历史观测敏感度','当前观测敏感度','历史动作敏感度']]
 for j,r in enumerate(nodes):
  assert P[j]==r['path']
  a,b=cuts[:,j,:2].mean(0)/den*100
  diff=(cuts[:,j,0]-cuts[:,j,1]).reshape(50,6).mean(1)
  ci=np.round(np.quantile(100*diff[ii].sum(1)/C['base'].reshape(50,6).mean(1)[ii].sum(1),[.025,.975]),3).tolist()
  r.update(a=round(a,3),b=round(b,3),ci=ci,n=round(C['counts'][:,j].mean(),2),sens=np.round(sen['fold'][j],3).tolist())
  r['links']=[]
  for k in np.argsort(-np.abs(s[:,j])):
   row=profiles[k]
   if row['n']<5:continue
   f,d=factor(row['kind']);sign=1 if s[k,j]>=0 else -1
   r['links'].append([int(k),sign,round(d+f*abs(s[k,j]),3),round(d+f*sign*t[k,j],3)])
  table.append([r['path'],r['path'].rpartition('.')[0],r['vectors'],r['windows'],r['gate'],r['a'],r['b'],round(a-b,3),*ci,r['n'],*r['sens']])
 csvout('265个节点的功能响应',table)
 table=[['类别','检验条件','物理字段','指标','单技能提名轨迹数','提名节点','方向','单技能训练','单技能测试','组合测试','组合轨迹数','下限','上限','进度分层','保留候选动作','第一层','第二层','第三层','第四层']]
 for r in profiles:
  row=[r['group'],r['name'],r['k'],r['kind'],r['n']]
  if 'path'in r:row+=[r['path'],r['sign'],r['train']['mean'],r['simple']['mean'],r['combo']['mean'],r['combo']['n'],*r['combo']['ci'],r.get('matched'),r['actual']['mean']]+[q['combo']['mean']for q in r['levels']]
  table.append(row)
 csvout('32项语义检查',table)
 imgs=photos(nodes)
 obj=dict(nodes=nodes,profiles=profiles,swap=swap,imgs=imgs)
 html=Path('atlas_template.html').read_text(encoding='utf-8-sig').replace('__DATA__',json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')))
 (out/'命题功能图谱.html').write_text(html,encoding='utf8')
 print('node count',len(nodes),'photos',len(imgs),len(html))
 with zipfile.ZipFile(out/'复核数据与脚本.zip','w',compression=zipfile.ZIP_DEFLATED)as z:
  for p in list(root.glob('*.*'))+list(Path('runs').glob('truth*'))+[Path('runs/adapt_vision.json')]+[Path(name)for name in ('extend_nsm.py','adapt_vision.py','eval_truth.py','tree.py','tree_cut.py','exchange.py','sensitivity.py','profile_tree.py','publish_tree.py','atlas_template.html','train.py','machine.py','robot.py','encode.py','prepare.py')]:
   z.write(p,p.as_posix())
if __name__=='__main__':pack()
