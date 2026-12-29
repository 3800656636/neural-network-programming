from world import *
import mujoco,traceback,re
from robosuite.utils.binding_utils import MjSim
def hook():
 original=MjSim.from_xml_string
 def revised(xml):
  xml=re.sub(r'file="([^"]+)"',lambda it:'file="'+relative(it[1])+'"',xml)
  return original(xml)
 def relative(n):
  q=Path(n).resolve()
  if not q.is_file():raise FileNotFoundError(q)
  return q.relative_to(Path.cwd()).as_posix() if Path.cwd() in q.parents else q.as_posix()
 MjSim.from_xml_string=staticmethod(revised)
def run(i):
 key=plus_meta[i]['task'];e=Trial(key,i)
 try:
  e.reset(0);print('OK',i,e.m.ngeom,e.m.nmesh,hashlib.sha256(e.rgb().tobytes()).hexdigest(),flush=True)
 finally:e.close()
if __name__=='__main__':
 for k in range(2):
  if k:hook()
  for i in sys.argv[1:]:
   try:run(int(i))
   except Exception as e:print('fail',k,i,repr(str(e))[:330],flush=True)
