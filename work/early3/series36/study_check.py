"""Offline cross-table validation. Only the Python standard library is needed."""
from pathlib import Path
import csv,math,hashlib,ast,json
from statistics import mean
root=Path(__file__).resolve().parent
if (root/'tables').is_dir():tbl=root/'tables'
else:tbl=root/'summary'
def rows(k):
 with (tbl/(k+'.csv')).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def filt(k,/,**key):
 return [r for r in rows(k)if all(r[t]==str(v)for t,v in key.items())]
def one(k,/,**key):
 a=filt(k,**key);assert len(a)==1,(k,key,len(a));return a[0]
def close(x,y,tol=1.e-8):
 assert abs(float(x)-float(y))<=tol,(x,y)
def main():
 if (root/'SHA256.json').exists():
  f=json.loads((root/'SHA256.json').read_text(encoding='utf-8'))
  for k,v in f.items():assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v,k
  print('integrity pass',len(f))
 for py in (root/'src' if (root/'src').exists()else root).glob('*.py'):
  ast.parse(py.read_text(encoding='utf-8-sig'),str(py))
 r=one('L30_vcheck',phase='robust',method='clean')
 assert int(r['n'])==512 and int(r['max'])==33
 close(r['success'],1);close(r['cost'],30.88,.005)
 close(one('L30_vcheck',phase='robust',method='random40')['success'],.4961,.00005)
 close(one('L30_play',mode='main')['item'],1)
 for m in ['noA','noB']:close(one('L30_play',mode=m)['item'],0)
 close(one('closed',method='none_8')['pass16'],.3232,.00005)
 close(one('closed',method='wrong_8')['pass16'],.6416,.00005)
 close(one('private',method='native')['item'],.125)
 for m,y in [('primary',.9813),('off',.0634)]:close(one('B3_frozen',model='replace',mode=m,k=4096)['whole'],y,.00005)
 print('alignment, execution, private-state checks passed')
 for n,y in [(0,.4900),(16,.9349),(-1,.9548)]:close(one('H_image_single',method='flow',examples=n)['acc'],y,.00005)
 f=one('H_finance',split='main',method='prog_1_0.5')
 assert float(f['lo6'])<0<float(f['hi6'])
 for lang,good in [('zh',720),('en',716)]:
  v=one('H_chain',lang=lang,source='allPrimitives',method='V')
  close(float(v['openWhole'])*720,good)
 close(one('V_unpaired_null',model='self',mode='sound')['accuracy'],.155)
 for b,x in [(16,.7949),(64,.8307),(384,.8609)]:
  sel=filt('H2_repeat',mode='screen',budget=b)
  assert len(sel)==20*24
  q=one('H2_summary',method='screen',budget=b)
  close(mean(float(r['complete'])for r in sel),q['complete']);close(q['complete'],x,.00005)
  close(float(q['complete'])-float(q['native']),q['gain'])
  close(float(q['gained'])-float(q['lost']),q['gain'])
 print('application and transfer checks passed')
 for g in ['full','return']:
  a=filt('Le_goals',goal=g)
  assert len(a)==768 and len(set(v['seed']for v in a))==256
  v=[r for r in a if r['main']=='1']
  assert len(v)==533
  for key in ['base','angle','speed','both','input','scalar','wrong']:
   q=one('Le_physical',goal=g,method=key,subset='moved')
   close(q['rmse'],mean(float(r[key])for r in v))
   close(q['within10'],mean(float(r[key])<=10 for r in v))
  assert all(r['both_choice']==r['input_choice'] for r in a)
  for table,size,n in [('Le_confirm',384,280),('Le_stable',768,533)]:
   entries=filt(table+'_detail',goal=g)
   assert len(entries)==size
   subset=[t for t in entries if float(t['motion'])>=5];assert len(subset)==n
   r=one(table,goal=g,subset='moved')
   before=[float(t['default'])for t in subset];after=[float(t['stable']) for t in subset]
   close(r['original'],mean(before));close(r['stable'],mean(after));close(r['saved'],mean(before)-mean(after))
   close(r['hit10'],mean(f<=10 for f in after))
   if g=='return'and n==280:
    assert [sum(z<=10 for z in x)for x in [before,after]]==[140,208]
    assert [sum(a-b>1.e-6 for a,b in zip(x,y))for x,y in [(before,after),(after,before)]]==[131,15]
    assert float(r['saved_lo'])>0
    changes=one('Le_switch',goal=g,change='all')
    assert [int(changes[k])for k in ['rescued','lost','moved_before','moved_after']]==[72,4,152,218]
    assert len(rows('Le_paths'))==1120
 print('LeWM physical trial and locked replication checks passed')
 n=sum(int(v['count'])for v in rows('primaryG'));assert n==63
 count=sum(int(v['n'])for v in rows('longG'))
 if (root/'tables').exists():assert count==27
 for v in rows('longG'):
  a=filt('longG_seed',size=v['size'],mode=v['mode']);assert len(a)==int(v['n'])
  for key in ['out32','in32','out16','in16']:close(v[key],mean(float(t[key])for t in a))
 close(one('Gpoly',degree=4,steps=32,tag='primary',held=1)['success'],.9204,.00005)
 print('scaling checks passed',n,count)
 print('PASS')
if __name__=='__main__':main()

