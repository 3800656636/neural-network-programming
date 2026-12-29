from pathlib import Path
import sys,pickle,hashlib,json,importlib,os
def data(name):
 mod='cross' if name.startswith('cross_') else name
 src=Path(mod+'.py')
 tag=hashlib.sha256(src.read_bytes()).hexdigest()
 dest=Path('data')/(name+'-'+tag[:16]+'.pkl')
 if dest.exists():
  with dest.open('rb')as f:return pickle.load(f)
 d=importlib.import_module(mod).prepare_one(name) if mod=='cross' else importlib.import_module(name).prepare()[0]
 assert d['name']==name
 print(name,[d[k].shape for k in ['train','cal','test']],list(d['cal_words']),flush=True)
 tmp=dest.with_suffix('.'+str(os.getpid())+'.tmp')
 with tmp.open('wb')as f:pickle.dump(d,f,protocol=5)
 tmp.replace(dest)
 return d
if __name__=='__main__':data(sys.argv[1])

