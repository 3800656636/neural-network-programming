"""Actual LIBERO feedback. Candidates depend only on frozen model history; goals are compiled writes."""
from compiler import *
import os,subprocess,tempfile,argparse
from encode import batch,encoder
from prepare import project
from PIL import Image
@torch.inference_mode()
def plan(m,w,x,a,code,mode,rng):
 p,v=reference(m,x,a)
 edit=compile_edits(w,v[:,-1],torch.tensor([code],device='cuda'),mode)
 target=m(x,choices(a)[:,-1],edit)[0][:,-1]
 order=rng.permutation(6)
 pick=choose(p[:,order],target).item()
 return int(order[pick])
@torch.inference_mode()
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--episodes',type=int,default=6,choices=range(1,51))
 parser.add_argument('--program',nargs='+',choices=NAMES)
 args=parser.parse_args()
 fixed=args.program is not None
 tag='custom'if fixed else 'live'
 net=encoder();stats=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 m,w=frozen();sha=digest(m);cmd=probes()
 def obs(img):
  return project(batch(net,img.reshape(-1,2,128,128,3)).half().float(),stats).half().float()[None]
 with tempfile.TemporaryDirectory(dir='runs')as tmp:
  path=Path(tmp).absolute()/'frame.npy'
  env=os.environ.copy();env.pop('PYTHONPATH',None)
  child=subprocess.Popen(['sim/Scripts/python.exe','-B','bridge.py',str(path)],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8',errors='replace')
  def send(**msg):
   print(json.dumps(msg),file=child.stdin,flush=True)
   for s in child.stdout:
    if s.startswith('@@'):
     pos,done=json.loads(s[2:])
     return np.load(path),np.asarray(pos),done
   raise RuntimeError('simulator exited')
  records=[];snaps=[]
  try:
   for i in range(args.episodes):
    seq=[NAMES.index(s)for s in args.program]if fixed else np.random.default_rng(988+i).permutation(6)
    for mode in (['write']if fixed else ['write','off','inverse','shift']):
     rng=np.random.default_rng(41+i)
     im,prev,_=send(reset=i)
     if mode=='write':initial=im.copy();start=prev.copy()
     else:assert np.array_equal(initial,im) and np.allclose(start,prev)
     x=obs(im);a=cmd[-1].repeat(1,3,1,1)
     if i==0:snaps.append(im[-1])
     for j,k in enumerate(seq):
      pick=plan(m,w,x,a,int(k),mode,rng)
      u=cmd[pick]
      im,pos,done=send(actions=u.cpu().tolist())
      if i==0:snaps.append(im[-1])
      delta=pos-prev;prev=pos
      # Position and success used only here, after the decision, for measurement.
      signed_mm=float(delta[k//2]*(-1)**int(k)*1000)
      records.append(dict(episode=i,mode=mode,step=j,requested=NAMES[k],picked=NAMES[pick],match=bool(k==pick),delta_mm=(delta*1000).tolist(),signed_mm=signed_mm,moved=signed_mm>5,goal=done))
      x=torch.cat([x[:,1:],obs(im)],1)
      a=torch.stack([a[:,1],u[None],cmd[-1][None]],1)
     print(i,mode,' '.join(NAMES[k]for k in seq),'->',' '.join(r['picked']for r in records[-len(seq):]),flush=True)
    Path(f'runs/{tag}.json').write_text(json.dumps(records,indent=1))
    if i==0 and len(seq)<50:
     tiles=np.stack(snaps).reshape(-1,len(seq)+1,128,128,3).transpose(0,2,1,3,4).reshape(-1,(len(seq)+1)*128,3)
     Image.fromarray(tiles).save(f'runs/{tag}.png')
  finally:
   child.stdin.close()
   try:child.wait(timeout=15)
   except subprocess.TimeoutExpired:child.kill();child.wait()
  assert child.returncode==0 and digest(m)==sha
  for mode in sorted(set(r['mode']for r in records)):
   z=[r for r in records if r['mode']==mode]
   print(mode,len(z),sum(r['match']for r in z),sum(r['moved']for r in z),sum(r['goal']for r in z))
if __name__=='__main__':main()

