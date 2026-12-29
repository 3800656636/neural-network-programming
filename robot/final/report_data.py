"""Build a data-only reader from sealed logs. Does not call the models or the simulator."""
from board import *
import io,os,pathlib,base64,re,shutil,itertools,statistics
a=Path('../../outputs/世界模型编程/封闭实验').resolve()
rec=a/'数据';replays=a/'回放'
for d in (a,rec,replays):d.mkdir(exist_ok=True,parents=True)
trials=Path('final/trials')
objects={'pot':'开炉放壶','fry':'开炉放锅','k4':'放碗关屉'}
envs={'all':'全部扰动','background':'背景','view':'视角','light':'光照','add':'干扰物','layout':'布局','clean':'原场景','appearance':'材质','multi':'复合变化','f1':'原版'}
pol={'main':'命题修正','raw':'原定位','fixed':'固定轨迹','wrist':'直接腕部','misplaced':'错址写入','direct':'直接调用','off':'关闭命令','badcmd':'错误命令地址','swap':'交换物体','reverse':'反转顺序','direct_fixed':'直接调用固定轨迹','opposite':'反向判断','protected':'保护命题','remote':'错址干预','direct_gate':'两簇直读','never':'不重抓','always':'恒重抓'}
def standard(x):
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,Path):return x.as_posix()
 if isinstance(x,np.ndarray):return x.tolist()
 raise TypeError(type(x))
def compact(o):return json.dumps(o,ensure_ascii=False,allow_nan=False,separators=(',',':'),default=standard)
def csvout(name,rows):
 if not rows:return
 f=rec/(name+'.csv')
 with f.open('w',encoding='utf-8-sig',newline='')as stream:
  w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader()
  for r in rows:
   w.writerow({k:compact(v)if isinstance(v,(dict,list))else v for k,v in r.items()})
def collect_stats(full):
 v={};ratings=[];runs=[];counts={};pairs=[]
 for pool in ('native','plus'):
  data,cov=found(pool,full)
  arms,diag=paired_sets(data)
  assert not diag['health'] and not diag['source_pose'],diag
  counts[pool]=[cov['recorded'],cov['planned']]
  for q in data:
   s=q['sim'];j=q['trace'];last=next((t['aim']for t in j if 'aim'in t),{})
   sig=last.get('signals',{});dep=card(q)[0]
   raw=dict(id=q['id'],block=bare(q),scene=q['scene'],variant=q['case'],group=dep,init_index=q['index'],arm=q['tag'],ordered=int(s['ordered']),
      stable=int(s['stable']),official_ever=int(s['ever']),within520=int(s['ordered']and s['steps']<=520),steps=s['steps'],error=typ(q),goals=s['goals'],first=s['first'],
      words=q['words'],choice=[e['choice']for e in j],action_mm=[[round(float(y)*1000,5) for y in e['shift']]for e in j],positions=last.get('positions'),
      target_mm=[round(1000*x,6)for x in sig.get('teacher',[])],errors_mm=[round(1000*x,6)for x in sig.get('residual',[])],init_hash=s['initsha'],
      image_hash=j[0]['frame'],camera_hash=last.get('cameras'),lock=q['lock'],date=q['utc'])
   runs.append(raw)
  sizes={'f1':11,'clean':5,'official':5,'repeat':2,'supp':5}
  clean={(u['main']['scene'],u['main']['index']):u for u in arms if len(u)==5 and bare(u['main'])=='clean'}
  if full:v.update(read(R/f'board_{pool}.json')['blocks'])
  for r in arms:
   if 'main'not in r:continue
   x=r['main'];b=bare(x);s=x['scene'];group=card(x)[0]
   if len(r)!=sizes[b]:continue
   c=clean.get((s,x['index']))
   same=bool(c and x['sim']['initsha']==c['main']['sim']['initsha'])
   aa={k:int(u['sim']['ordered'])for k,u in r.items()}
   ok=aa['main'];ref=aa['raw']
   t=dict(block=b,task=s,case=x['case'],group=group,index=x['index'],name=meta.get(x['case'],{}).get('name'),**aa,matched_clean=same,initsha=x['sim']['initsha'])
   if same:
    t['clean_raw']=int(c['raw']['sim']['ordered']);t['clean_main']=int(c['main']['sim']['ordered'])
    t['new_loss']=int(t['clean_raw']and not ref);t['rescue']=int(t['new_loss']and ok)
   pairs.append(t)
   if b!='clean':
    ratings.append(dict(block=b,task=s,k=x['case'],family=group,index=x['index'],clean=t.get('clean_raw',None),
       same=same,outcome=aa,steps=x['sim']['steps']))
 csvout('01_逐回合执行',runs);csvout('02_同起点对照',pairs)
 return v,ratings,counts
def pilot():
 x=read(R/'loop_summary.json')
 rows=[]
 for r in read(R/'loop_pairs.json'):
  s=dict(id=r['id'],seed=r['episode'],stress=r['j'],start=r['init'],image=r['rgb'],first_held=r['first_held'],first_gate=r['first_gate'],first_width_m=r['aperture'],second_held=r['second_held'],second_gate=r['second_gate'])
  for k,v in r['path'].items():
   rows.append(dict(**s,mode=k,source=v['id'],measured=k in ('main','reverse','live_exchange','live_remote'),success=int(v['success']),retry=int(v['retry']),steps=v['steps']))
 csvout('03_原生条件分支',rows)
 labels=[];truth=[]
 for name,file in [('持壶','confirm_cup'),('直接换锅','confirm_pan'),('开度受限','challenge_cup'),('在锅上重新定位','challenge_pan')]:
  d=read(R/(file+'.json'));h='metrics'in d
  q=d['metrics']['gate05']if h else d['all']['gate'];ref=d['metrics']['aperture']if h else d['all']['width']
  labels.append(dict(title=name,n=len(d['labels']),correct=q['TP']+q['TN'],auc=q['auc'],ba=q['bal'],width=ref['TP']+ref['TN'],fp=q['FP'],fn=q['FN']))
  pred=d['pred']if h else d['values']
  for i,key in enumerate(d['ids']):
   truth.append(dict(id=key,suite=file,physical=d['labels'][i],**{k:v[i]for k,v in pred.items()}))
 csvout('04_单技能判断',truth)
 causal=read(R/'confirm_cup.json')['causal']['1x1']
 return dict(data=x,recognition=labels,causal={k:dict(flip=v['count'],acc=v['after']['acc'],error=v['error_delta'][0])for k,v in causal.items()})
def blind(full):
 d=read(R/'d2_summary.json')
 e=read(R/'wrist_summary.json')if (R/'wrist_summary.json').exists()else None
 w=read(R/'wc_summary.json')if (R/'wc_summary.json').exists()else None
 if full:assert e and w
 records=[];selected=[]
 def add(name,q,t):
  v=dict(name=name,n=q['n'],correct=q['correct'],auc=q['auc'],ba=q['ba'],interval=q.get('auc_interval'),sample=t,tp=q['tp'],tn=q['tn'],fp=q['fp'],fn=q['fn'])
  selected.append(v)
 for p,label in [('cam','外部'),('hand','腕部')]:
  for name,q in d[p]['cls'].items():records.append(dict(sample='D2',model='C',view=p,read=name,**q))
 for key,name in [('blind','C 外部原门'),('slot','C 外部槽位')]:add(name,d['cam']['cls'][key],'D2')
 add('C 腕部重选门',d['hand']['cls']['local_gate'],'D2')
 add('关夹差对照',d['baselines']['impedance'],'D2')
 shutil.copyfile(R/'independent_scores.csv',rec/'05_公开实机D2.csv')
 if e:
  shutil.copyfile(R/'wrist_scores.csv',rec/'06_公开实机W.csv')
  for name,q in e['cls'].items():
   records.append(dict(sample='W',model='C'if name.startswith('old_')else'W',view='hand',read=name,**q))
  for k,label in [('old_local_gate','C 腕部重选门'),('auto_gate','W 腕部原门'),('auto_neuron','W 单神经元'),('motor_gate','W 机械代理选门'),('sensor_impedance','关夹差对照')]:
   add(label,e['cls'][k],'W')
 if w:
  add('W 按干预选门',w['score'],'W');records.append(dict(sample='W',model='W',view='hand',read='causal_gate',**w['score']))
  z=read(R/'wc_output.json')
  csvout('06b_干预选门',[dict(num=i,gate=n,**{tag:q['score'][i]for tag,q in z['tests'].items()if isinstance(q,dict)})for i,n in enumerate(z['values'])])
 csvout('07_实机读出总表',records)
 return selected
def testables(full):
 extra={}
 for k,label in [('bridge','08_单机位配对'),('field','09_真实模型迁移')]:
  p=R/(k+'_pairs.json');rows=[]
  if full:assert p.exists()
  if not p.exists():continue
  for v in read(p):
   for name,z in v['arms'if k=='bridge'else'paths'].items():
    rows.append(dict(id=v['id'],case=v['case'],group=v['group'],key=v['key'],seed=v['seed'],stress=v['stress'],init=v['init'],called=int(v['called']),
     held=v['held'],mode=name,score=v['scores'if k=='bridge'else'score'][name],branch=z['id'],retry=int(z['retry']),success=int(z['success']),steps=z['steps'],budget=int(z['success']and z['steps']<=520)))
  csvout(label,rows)
  q=read(R/(k+'_summary.json'));extra[k]={}
  for g,t in q['blocks'].items():
   if k=='bridge':t=t['all']
   extra[k][g]=dict(n=t['n'],calls=t['n']-t['no_decision']if k=='bridge'else t['called'],
       scores={s:x['success']for s,x in t['branches'if k=='bridge'else'arms'].items()})
 return extra

def framepack(entry):
 # Lossless serialization of the unmodified simulator frames. No external videos in this report.
 from PIL import Image
 src=trials/(entry['id']+'.npz')
 name=entry['id']
 assert re.fullmatch('[A-Za-z0-9_]+',name)
 file=replays/(name+'.js')
 if not file.exists():
  with np.load(src)as z:v=z['v']
  assert v.dtype==np.uint8 and v.shape[1:]==(128,128,3)
  a=[]
  for i in v:
   f=io.BytesIO();Image.fromarray(i).save(f,format='PNG',compress_level=2)
   a.append('data:image/png;base64,'+base64.b64encode(f.getvalue()).decode('ascii'))
  temp=file.with_suffix('.tmp')
  temp.write_text('window.loadScene('+compact(name)+','+compact(a)+')',encoding='utf8')
  temp.replace(file)
 return name
def clips(full):
 rows=[];index=[]
 def pair(a,b,part,label,aa,bb,description):
  for t in [a,b]:
   if not (trials/(t['id']+'.npz')).exists():return
  assert a['sim']['initsha']==b['sim']['initsha']
  out=dict(group=part,label=label,note=description,legs=[])
  for t,na in [(a,aa),(b,bb)]:
   leg=dict(id=framepack(t),tag=na,steps=t['sim']['steps'],ok=t['sim']['ordered'],first=t['sim']['first'])
   out['legs'].append(leg)
  rows.append(out)
  index.append(dict(title=label,group=part,armA=aa,armB=bb,idA=a['id'],idB=b['id'],okA=out['legs'][0]['ok'],okB=out['legs'][1]['ok'],init=a['sim']['initsha']))
 for k in ['plus','native']:
  data,cov=found(k,full)
  for block in paired_sets(data)[0]:
   if 'main'not in block or 'raw'not in block:continue
   v=block['main']
   if not v['vid']:continue
   title=objects[v['scene']]+' · '
   if k=='plus':
    if bare(v)=='clean':continue
    if bare(v)=='repeat':continue
    title+=envs[card(v)[0]]+' #'+str(v['case'])
    pair(v,block['raw'],'F2',title,'命题修正','原定位','同一起点与命令，第四轮内部位置修正使用腕部估计。')
   else:
    title+='起点 '+str(v['index'])
    for tag in ['raw','swap','reverse']:
     if tag not in block:continue
     pair(v,block[tag],'F1',title+' · '+pol[tag],'主程序',pol[tag],'按先开炉后放置且末五步稳定计分。反向顺序即使满足两个最终条件，也不符合严格程序。')
 for f,part,prefix in [('loop','F3','call'),('bridge_live','单机位','switch'),('field_live','实机模型移植','testW')]:
  v={q['id']:q for q in lines(R/(f+'.jsonl'))}
  options=[]
  for uid,r in v.items():
   if f=='loop':
    if r['alternative']:continue
    other=uid[:-1]+'1'
    label='移壶 · '+str(r['episode']);first=r['sim']['physical']
    method='原生门判断'
   else:
    if r['mode']!='protected':continue
    other=uid.replace('_protected','_opposite')
    label=envs[r['group']]+' · '+str(r['seed']);first=r['sim']['diagnosis']
    method='转移后判断'
   if other not in v or not (trials/(uid+'.npz')).exists():continue
   label+=' · '+('带偏差'if r['stress']else'常规')
   if first:
    status='带物'if first[0]['held']else'未带物'
    desc=f"第一次判决前，物理审计为{status}。程序选择"+('重抓一次。'if r['retry']else'继续搬运。')
   else:desc='在条件函数调用前终止。'
   options.append((r,v[other],part,label,method,'首次判断取反',desc))
  # Limit the offline viewer to one example for each combination of observed
  # outcomes per family and fault status. Keep all identities in the raw CSV.
  seen=set()
  for q in sorted(options,key=lambda x:x[0]['id']):
   u,b=q[:2]
   grp=u.get('group','call')
   key=(grp,u['stress'],u['sim']['ordered'],b['sim']['ordered'])
   if key in seen:continue
   seen.add(key);pair(*q)
 csvout('10_回放索引',index)
 return sorted(rows,key=lambda r:(r['group']!='F2',not(r['legs'][0]['ok']and not r['legs'][1]['ok']),r['label']))
def main(full=True):
 summary,tab,counts=collect_stats(full)
 data=dict(names=objects,groups=envs,pol=pol,complete=full,cases=tab,coverage=counts,grip=pilot(),real=blind(full),extra=testables(full),video=clips(full),conf={})
 for typ in ['official','supp','repeat','clean','f1']:
  if typ not in summary:continue
  for scene,item in summary[typ].items():
   for g,d in item.items():
    for k,v in d['contrast'].items():
     data['conf']['/'.join((typ,scene,g,k))]=dict(ci=v['cluster_ci'],units=v['clusters'],init=v.get('init_ci'),n=v['n'],paid=v['main'],base=v['base'],won=v['won'],lost=v['lost'])
 s=(Path('final/reader.html')).read_text(encoding='utf-8-sig');assert s.count('REPLACE_JSON')==1
 s=s.replace('REPLACE_JSON',compact(data).replace('<','\\u003c'))
 (a/'实验对照.html').write_text(s,encoding='utf8')
 print('included',counts,len(tab),len(data['video']),'pairs of video at',a)
if __name__=='__main__':main('preview'not in sys.argv)

