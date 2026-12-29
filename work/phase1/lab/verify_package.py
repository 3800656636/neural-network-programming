"""Standard-library check of a phase-one evidence folder or zip. No model weights or network."""
import csv,json,io,statistics,hashlib,zipfile,sys
from pathlib import Path
def check(target):
 path=Path(target);z=zipfile.ZipFile(path)if path.is_file()else None
 def data(k):
  return z.read(k)if z else (path/k).read_bytes()
 def obj(k):return json.loads(data(k).decode('utf-8-sig'))
 def csvfile(k):return list(csv.DictReader(io.StringIO(data('lab/record/'+k+'.csv').decode('utf-8-sig'))))
 manifest=obj('files.json')
 for k,h in manifest.items():assert hashlib.sha256(data(k)).hexdigest()==h,k
 groups={};search=[]
 for r in csvfile('sim_trials')+csvfile('camera_trials'):
  k=r['group']
  if k=='F_search':search.append(r);continue
  k=k.removesuffix('_ext')
  i=int(r['id']);rows=groups.setdefault(k,{})
  assert i not in rows,(k,i)
  rows[i]=r
  if int(r['stable']):assert int(r['ever'])and int(r['inside'])and int(r['closed'])
 s=obj('lab/record/sim_summary.json');c=obj('lab/record/camera_summary.json')
 required={**s['groups'],**c['groups']}
 assert set(required)==set(groups)
 for k,v in required.items():
  rows=groups[k]
  assert len(rows)==v['n']
  for col in ('stable','ever','ordered'):
   assert sum(int(d[col])for d in rows.values())==v[col],k
  log='lab/trials/'+k+'.jsonl'
  raw=[json.loads(t)for t in data(log).decode('utf-8-sig').splitlines()if t]
  if 'lab/trials/'+k+'_ext.jsonl'in manifest:
   raw+=[json.loads(t)for t in data('lab/trials/'+k+'_ext.jsonl').decode('utf-8-sig').splitlines()if t]
  assert len(raw)==len(rows)
  for r in raw:
   q=rows[r['i']]
   assert q['first_frame_sha']==r['steps'][0]['frame_sha']
   assert int(q['stable'])==int(r['result']['stable'])
   assert int(q['frames'])==r['result']['frames']
   assert int(q['ordered'])==int(bool(r['result']['stable']and r['result']['in_at']<r['result']['closed_at']))
 for q in [*s['pairs'].values(),c['write'],c['wrong']]:
  k,j=q['comparison'].split('__');ids=set(groups[k])&set(groups[j]);assert len(ids)==q['n']
  d=[int(groups[k][i]['stable'])-int(groups[j][i]['stable'])for i in ids]
  assert d.count(1)==q['improved']and d.count(-1)==q['worse']
  assert sum(groups[k][i]['first_frame_sha']==groups[j][i]['first_frame_sha']for i in ids)==q['same_frame']
 sel=s['feedback'];assert len(search)==40
 counts=[sum(int(r['stable'])for r in search if r['program']==a)for a in sel['table']]
 assert counts==sel['successes']and counts.index(max(counts))==sel['choice']
 assert not {r['first_frame_sha']for r in search}&{r['first_frame_sha']for r in groups['F_best'].values()}
 assert all(r['program']==sel['program']for r in groups['F_best'].values())
 rows=csvfile('multiview');v=obj('lab/record/multiview.json')
 for k in ['main','side','wrist']:
  t=[u for u in rows if u['view']==k]
  assert len(t)==20 and sum(int(u['n'])for u in t)==2105
  for j in ['coef','wrong','auc','normal','erase']:
   assert abs(statistics.mean(float(u[j])for u in t if u[j])-v[k]['stats'][j]['mean'])<1.e-8,(k,j)
 a=csvfile('wrist_signs');p=csvfile('wrist_pairs')
 assert len(a)==2346 and len(p)==1347
 def acc(rows,col):
  eps={r['episode']for r in rows}
  return statistics.mean(statistics.mean(int(r[col])==int(r['truth'])for r in rows if r['episode']==i)for i in eps)
 stud=obj('lab/record/student.json')['summary'];transfer=obj('lab/record/transfer.json');wrist=obj('lab/record/wrist_result.json')['summary']
 for k,v in [('student',stud['student']),('shift',stud['wrong']),('teacher',transfer['transfer']),('raw',wrist['visual']),('initial',wrist['unchanged']),('learned',wrist['write'])]:
  assert abs(acc(a,k)-v['mean'])<1.e-8,k
 for k,v in [('student',stud['two_student']),('shift',stud['two_wrong']),('initial',stud['two_prior'])]:assert abs(acc(p,k)-v['mean'])<1.e-8
 verified=obj('lab/record/independent.json')
 assert verified['sha']==hashlib.sha256(data('lab/record/student_pred.npy')).hexdigest()
 print('PASS',len(manifest),'files,',sum(len(t)for t in groups.values())+len(search),'simulation trials,',len(rows),'episode-view rows,',len(a),'axis observations,',len(p),'axis pairs.')
 if z:z.close()
if __name__=='__main__':check(sys.argv[1]if len(sys.argv)>1 else Path(__file__).resolve().parent)
