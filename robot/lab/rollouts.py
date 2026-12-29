"""Recompute all results from JSONL, including paired cases and frozen inputs. No GPU required."""
from offline_stats import *
import math,hashlib,sys
from collections import Counter
P=L/'plan'
def fingerprint(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def verify_lock():
 files=['lock','lock_mix','lock_feedback','lock_baseline','lock_vision_valid','lock_mediation']
 evidence=[]
 for file in files:
  for d in read(P/(file+'.json')):
   path=Path(d['Path'].replace('\\','/').split('/phase1/')[-1])
   if not path.exists():raise FileNotFoundError(path)
   assert d['Hash'].lower()==fingerprint(path),str(path)
   evidence.append(dict(plan=file,path=path.as_posix(),sha256=d['Hash'].lower()))
 savecsv(R/'locked_inputs.csv',evidence)
 return len(evidence)
def readrows(tag):
 path=S/(tag+'.jsonl')
 return [json.loads(r)for r in path.read_text(encoding='utf-8').splitlines()if r.strip()]if path.exists()else []
def ordered(r):
 y=r['result'];a=y['in_at'];b=y['closed_at']
 return bool(a!=None and b!=None and 0<a<b and y['stable'])
def stable(r):return bool(r['result']['stable'])
def flag(r):return bool(r['result']['ever'])
def sight(r):return r['steps'][0]['frame_sha']
def wilson(x,n):
 z=1.959963984540054;p=x/n
 c=(p+z*z/(2*n))/(1+z*z/n);h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
 return max(0,c-h),min(1,c+h)
def brief(rows):
 n=len(rows);a=sum(map(stable,rows));events=sum(map(flag,rows))
 r=dict(n=n,stable=a,rate=a/n,ever=events,ordered=sum(map(ordered,rows)),ci=wilson(a,n),inside=sum(int(y['result']['last'][0])for y in rows),closed=sum(int(y['result']['last'][1])for y in rows),frames=np.mean([y['result']['frames']for y in rows]),start_count=len(set(map(sight,rows))),ids_failure=[y['i']for y in rows if not stable(y)])
 r['ids']=dict(Counter('/'.join(map(str,[s['option']for s in y['steps']]))for y in rows))
 if 'before'in rows[0]['steps'][0]:
  w=[y['steps'][0]for y in rows]
  r.update(mae_before=np.mean([abs(s['before']-s['requested'])for s in w]),mae_after=np.mean([abs(s['ratio']-s['requested'])for s in w]))
 return r
def pair(name,a,b,strict=True):
 z={y['i']:y for y in b};diff=[];wins=[];lost=[];counts=[0,0];match=0
 for y in a:
  i=y['i']
  if i not in z:continue
  match+=int(sight(y)==sight(z[i]))
  if strict:assert sight(y)==sight(z[i]),(name,i)
  counts[0]+=int(stable(y));counts[1]+=int(stable(z[i]))
  v=int(stable(y))-int(stable(z[i]));diff.append(v)
  if v>0:wins.append(i)
  if v<0:lost.append(i)
 assert diff
 return dict(comparison=name,first=counts[0],second=counts[1],same_frame=match,win_ids=wins,lost_ids=lost,**conf(diff))
def dataset(strict):
 groups={};raw={};missing=[]
 for name in ['main','domains','mix','mixdomain','extras','baseline']:
  d=read(P/(name+'.json'))
  if name=='baseline':d={'control':d['cases']}
  for k,cases in d.items():
   for c in cases:
    tag=c['tag'];data=readrows(tag)
    want=c['ids']
    if len(want)!=len(data):missing.append([tag,len(want)-len(data)])
    assert [y['i']for y in data]==want[:len(data)],tag
    for y in data:
     assert y['key']==k and y['view']==c.get('view',0)
     assert len(y['steps'])==2 and len(sight(y))==64
     if name!='baseline':
      assert y['mode']==c.get('mode','write') and y['adapt']==c.get('adapt',True)
     if stable(y):assert flag(y)and all(y['result']['last']),tag
    if data:raw[tag]=data
    if data:groups.setdefault(tag.removesuffix('_ext'),[]).extend(data)
 for tag in ['F_fixed','F_order','F_best']:
  data=readrows(tag);ids=read(P/'feedback.json')['test']
  assert [d['i']for d in data]==ids[:len(data)]
  if len(data)!=len(ids):missing.append([tag,len(ids)-len(data)])
  if data:groups[tag]=raw[tag]=data
 if strict:assert not missing,missing
 for k,v in groups.items():
  assert len(v)==len(set(y['i']for y in v)),k
  v.sort(key=lambda r:r['i'])
 return raw,groups,missing
def reshaped(tag,y):
 s=y['steps'];e=y['result']
 return dict(group=tag,key=y['key'],id=y['i'],mode=y['mode'],program=';'.join(y['program'])if isinstance(y['program'],list)else y['program'],view=y['view'],adapted=int(y['adapt']),codes='|'.join(str(h['option'])for h in s),
         alpha_before=s[0].get('before'),alpha=s[0].get('ratio'),grasp_mm_x=round(s[0]['shift'][0]*1000,4),grasp_mm_y=round(s[0]['shift'][1]*1000,4),frames=e['frames'],inside_at=e['in_at'],close_at=e['closed_at'],finish_at=e['finished_at'],inside=int(e['last'][0]),closed=int(e['last'][1]),ever=int(flag(y)),stable=int(stable(y)),ordered=int(ordered(y)),first_frame_sha=sight(y))
def changes(tags,groups):
 out={}
 for a,b in tags:
  if a not in groups or b not in groups:continue
  if not(set(q['i'] for q in groups[a])&set(q['i']for q in groups[b])):continue
  name=a+'__'+b
  out[name]=pair(name,groups[a],groups[b],groups[a][0]['view']==groups[b][0]['view'])
 return out
def check_feedback():
 lock=read(R/'feedback_selection.json')
 f=readrows('F_search')
 assert len(f)==40 and len({sight(z)for z in f})==4
 assert all(len({v['i']for v in f if v['arm']==k})==4 for k in range(10))
 assert not {sight(z) for z in f}&{sight(z) for z in readrows('F_best')}
 count=np.ones((10,2),dtype=int)
 for i,row in enumerate(f):
  count[row['arm'],int(stable(row))]+=1
  assert np.allclose(lock['cal'][i]['beta_mean'],count[:,1]/count.sum(1))
 assert lock['choice']==int(count[:,1].argmax())
 assert all(v['program']==lock['program']for v in readrows('F_best'))
 return dict(choice=lock['choice'],program=lock['program'],table=lock['table'],successes=(count[:,1]-1),p=lock['p'])
def results(strict=True):
 verify=verify_lock();raw,g,missing=dataset(strict)
 sumup={k:brief(h)for k,h in g.items()}
 stages={k:brief(h)for k,h in raw.items()}
 tags=[('M_A','M_cut'),('M_B','M_Bcut'),('M_B','M_A'),('M_A','M_open'),('M_A','M_direct'),('M_A','D_camera'),('M_A','D_fixed'),('M_A','M_off'),('M_A','M_wrong'),('M_A','M_scramble'),('M_red_fixed','M_red_raw'),('M_blue_fixed','M_blue_raw'),('M_Bred_fixed','M_Bred_raw'),('M_red_fixed','M_A'),('M_blue_fixed','M_A'),('M_Bred_fixed','M_B'),('F_best','F_fixed'),('F_best','F_order'),('A_red_after','A_red_before'),('A_blue_after','A_blue_before'),('B_red_after','B_red_before'),('A_main','A_direct'),('A_main','A_reverse')]
 compares=changes(tags,g)
 pack=dict(locks=verify,missing=missing,groups=sumup,stages=stages,pairs=compares)
 print('success',[(k,str(t['stable'])+'/'+str(t['n']))for k,t in sumup.items()])
 print('next',missing)
 if strict:
  pack.update(feedback=check_feedback())
  savecsv(R/'sim_trials.csv',[reshaped(k,y)for k,h in raw.items()for y in h]+[reshaped('F_search',y)for y in readrows('F_search')])
  savecsv(R/'sim_comparisons.csv',[{k:v for k,v in z.items()if k not in ['win_ids','lost_ids']}for z in compares.values()])
  dump(R/'sim_summary.json',pack)
 return pack
if __name__=='__main__':results('partial'not in sys.argv)
