from assets import *
import zlib,struct,re,binascii
base=p.Path("final/lp/libero/libero");sub=base/"assets"
def entries():
 for l in open(D/'small.jsonl',encoding='utf8'):yield json.loads(l)
def required():
 schemes={}
 src=(base/'envs/objects/custom_objects.py').read_text(encoding='utf8')
 for name,body in re.findall('class (\\w+)\\(CustomObjects\\)(.*?)(?=\\nclass |\\Z)',src,re.S):
  m=re.search(r'assets/(new_objects/[^/]+/[^/]+/)',body)
  if m:schemes['_'.join(re.sub('([A-Z0-9])',r' \1',name).split()).lower()]=m.group(1)
 ids=json.loads((base/'benchmark/task_classification.json').read_text())['libero_10']
 ref=set()
 for t in ids:
  if t['name'].startswith(('KITCHEN_SCENE3_','KITCHEN_SCENE4_')) and '_add_' in t['name']:
   text=(base/'bddl_files/libero_10'/(t['name']+'.bddl')).read_text()
   cats=re.findall(r' - ([\w_]+)',text.split('(:objects')[-1].split('(:obj_of_interest')[0])
   ref.update(schemes[n]for n in cats if n in schemes)
   assert all(n in schemes or n in ['chefmate_8_frypan','akita_black_bowl','wine_bottle','wine_rack','moka_pot']for n in cats),cats
 print('novel assets',len(ref),flush=True)
 return tuple(sorted(ref))
def extract(sel):
 rd=Z()
 sel=sorted(sel,key=lambda x:x[1]);pieces=set();todo=[]
 for n,o,c,s,crc in sel:
  assert not ('..' in n or n.startswith('/') or ':'in n)
  f=sub/n
  if f.exists() and f.stat().st_size==s and zlib.crc32(f.read_bytes())==crc:continue
  pieces.update(range(o//rd.step,(o+c+512)//rd.step+1));todo.append((n,o,c,s,crc))
 print('entries',len(sel),'needed',len(todo),'parts',len(pieces),flush=True)
 t=time.time()
 def pull(i):
  try:return rd.piece(i)
  except Exception as e:print('piece failed',i,str(e),flush=True)
 with cf.ThreadPoolExecutor(max_workers=6)as pool:
  for i,q in enumerate(pool.map(pull,sorted(pieces))):
   if i%12==0:print(i,'parts',round(time.time()-t,1),flush=True)
 for n,o,c,s,crc in todo:
  rd.seek(o);header=rd.read(30);assert header[:4]==b'PK\x03\x04'
  m=struct.unpack('<H',header[8:10])[0];l,w=struct.unpack('<2H',header[26:])
  path=rd.read(l).decode();assert path.endswith('/assets/'+n),path
  rd.read(w);data=rd.read(c);assert m in (0,8)
  if m==8:data=zlib.decompress(data,-15)
  assert len(data)==s and zlib.crc32(data)==crc,n
  f=sub/n;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(data)
 print('verified',len(sel),flush=True)
if __name__=='__main__':
 req=required()
 def select(n):
  if len(sys.argv)>1:return n.startswith(tuple(sys.argv[1:]))
  if n.startswith('new_objects/'):return n.startswith(req) and ('/usd/MJCF/' in n or '/material/'in n)
  if n.startswith('scenes/'):return n.endswith('.xml') and ('kitchen'in n or n.count('/')==1)
  return not n.startswith(('stable_hope_objects/','textures/'))
 extract([v for v in entries()if select(v[0])])
