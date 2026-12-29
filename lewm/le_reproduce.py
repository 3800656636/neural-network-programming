"""Recompute the physical scores offline, optionally redo frozen inference.
Runs in a separate temporary directory. The supplied evidence stays read-only.
"""
from pathlib import Path
import gc,os,sys,json,csv,argparse,tempfile,shutil,hashlib
import numpy as np
here=Path(__file__).resolve().parent
def digest(path):
 h=hashlib.sha256()
 with path.open('rb')as f:
  while block:=f.read(262144):h.update(block)
 return h.hexdigest()
def originals():
 p=here/'SHA256.json'
 if not p.exists():raise RuntimeError('Use the unpacked release containing SHA256.json')
 manifest=json.loads(p.read_text(encoding='utf-8'))
 for k,v in manifest.items():assert digest(here/k)==v,k
 f=here/'data/lewm/locked/manifest.json'
 assert digest(f)=='0351c485d4dd7e9ed14e6fafddce70491c05105599750ff97b89ba769c04084c'
 for k,v in json.loads(f.read_text(encoding='utf-8')).items():
  if not k.endswith('weights.pt'):assert digest(here/k)==v,k
 print('Files verified',len(manifest),flush=True)
def fixtures():
 home=Path('data/lewm')
 parts=[]
 for b in range(0,256,8):
  d=dict(np.load(home/f'grade{b:03d}.npz'))
  opts=np.load(home/f'obs{b:03d}.npz')['actions']
  assert not (opts[:,None]==d['witness'][:,:,None]).all((-1,-2)).any()
  parts.append(d)
 g={k:np.concatenate([p[k]for p in parts])for k in parts[0]}
 old=np.load('raw/le_choices.npz')
 assert np.array_equal(old['select'],old['cost'].argmin(-1))
 ix=old['select']
 assert np.array_equal(g['end'][np.arange(256)[:,None,None],ix,:5],np.load('raw/le_trace.npz')['selected'][...,-1,:])
 nw=np.load('raw/le_stable.npz')
 assert np.array_equal(nw['choices'],nw['cost'].argmin(-1))
 assert np.array_equal(g['end'][np.arange(256)[:,None],nw['choices'],:5],np.load('raw/le_trace_stable.npz')['trajectory'][:,0,:,-1])
 check=np.load('data/lewm/locked/decisions.npz');sel=check['ix']
 assert np.array_equal(sel,check['costs'].argmin(-1))
 a=np.concatenate([np.load(home/f'locked/end{k}.npz')['end']for k in range(0,128,8)])
 assert np.array_equal(a[np.arange(128)[:,None,None],sel,:5],np.load('raw/le_trace_confirm.npz')['trajectory'][...,-1,:])
 print('Consistent scored trajectories',ix.size+nw['choices'].size+sel.size,flush=True)
def physical():
 from le_score import grade
 import le_confirm,runpy
 grade()
 runpy.run_module('le_stablescore',run_name='__main__')
 le_confirm.score()
def audit_tables(compare):
 from stats36 import read
 for stem in ['Le_physical','Le_differences','Le_interaction','Le_stable','Le_confirm']:
  path=Path('summary')/(stem+'.csv')
  act=read(path);ref=read(here/path)
  assert len(act)==len(ref)
  if compare:
   for i,(a,b)in enumerate(zip(act,ref)):
    assert a.keys()==b.keys()
    for k in a:
     if a[k]!=b[k]:assert abs(float(a[k])-float(b[k]))<=1.e-8,(stem,i,k,a[k],b[k])
 print('All scores match' if compare else 'Scores recomputed from new choices, see differences above',flush=True)
def inference(model,device):
 assert digest(model)=='48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607','Unexpected weight digest'
 shutil.copyfile(model,'data/lewm/weights.pt')
 os.environ.update(PUSHT_ACTIONS='data/lewm/not_used',LE_DEVICE=device)
 import le_net,le_plan,le_stable,le_confirm,torch
 with torch.inference_mode():
  net=le_net.Frozen(device);le_net.encode(net);del net
  le_plan.deploy();le_stable.stable()
  le_confirm.predict()
 match=True
 for file,key in [('raw/le_choices.npz','select'),('raw/le_stable.npz','choices'),('data/lewm/locked/decisions.npz','ix')]:
  x=np.load(file)[key];ref=np.load(here/file)[key];same=int((x==ref).sum())
  print('Matching choices',file,same,x.size,flush=True)
  match=match and same==x.size
 return match
def main():
 arg=argparse.ArgumentParser()
 arg.add_argument('--model',type=Path,help='path to official weights.pt')
 arg.add_argument('--device',choices=['cpu','cuda'],default='cpu')
 arg.add_argument('--save',type=Path,help='new, empty output directory')
 args=arg.parse_args()
 model=args.model.resolve()if args.model else None
 dest=args.save.resolve()if args.save else None
 if dest is not None and dest.exists():raise ValueError('Choose a new results directory')
 originals();cwd=Path.cwd()
 with tempfile.TemporaryDirectory(prefix='lewm-')as work:
  work=Path(work)
  for name in ['data','raw','summary']:shutil.copytree(here/name,work/name,ignore=shutil.ignore_patterns('weights.pt'))
  try:
   os.chdir(work)
   fixtures()
   match=inference(model,args.device)if model else True
   physical();audit_tables(match)
   if match:
    import le_explain
    le_explain.explain()
   if dest:shutil.copytree(work/'summary',dest,ignore=shutil.ignore_patterns('*.json'))
  finally:
   os.chdir(cwd)
   gc.collect()
if __name__=='__main__':main()

