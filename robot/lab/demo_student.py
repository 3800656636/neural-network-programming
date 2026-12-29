"""Offline demonstration. Run python demo_student.py [--window 8 --axes 1,3] [--misplace].
This program reads two weights and a short array of image features. No motor input, text model,
simulation, ground truth, external teacher, network access or hardware interface.
"""
import argparse,itertools,sys
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from model_core import NSMB,Directions,Program
DIR=Path(__file__).resolve().parent
def load(device):
 def read(name):return torch.load(DIR/name,weights_only=True,map_location=device)
 a=read('C.pt');b=read('wrist_student.pt');assert a['sha']==b['sha']
 world=NSMB().to(device)
 student=Directions(256).to(device)
 for net,d in [(world,a),(student,b)]:
  net.load_state_dict(d['net'],strict=True)
  net.eval().requires_grad_(False)
 return world,student
def make_codes(net,decoder,history):
 # Only the three already observed images influence these directions.
 x=history
 a=x.new_zeros(len(x),3,4,7);a[:,:,:,6]=.5
 h=net(x,a)[1][:,-1]
 feat=torch.cat([x[:,-1],x[:,-1]-x[:,-2],h],-1)
 raw=decoder(feat)
 where=raw.square().mean((2,3)).topk(32).indices
 d=raw.gather(1,where[...,None,None].expand(-1,-1,3,256))
 d=.12*d/d.square().mean((1,3),keepdim=True).sqrt().clamp_min(1.e-7)
 return where,d,a
def forecast(net,x,a,where,value):
 program=Program(576+where,value,value.new_ones(where.shape))
 return net(x,a,program)[0][:,-1]
def query(net,decoder,x,axes,wrong=False):
 where,d,a=make_codes(net,decoder,x)
 if wrong:where=(where+53)%144
 table=list(itertools.product((-1,1),repeat=len(axes)))
 out=[]
 for signs in table:
  k=1. if len(axes)==1 else .7
  v=k*sum(sign*d[:,:,axis-1]for axis,sign in zip(axes,signs))
  out.append(forecast(net,x,a,where,v))
 return torch.stack(out,1),table,where
def score(prediction,observed):
 return (prediction-observed[:,None]).square().mean((2,3))
@torch.inference_mode()
def run():
 ap=argparse.ArgumentParser()
 ap.add_argument('--window',type=int,choices=range(16),default=8)
 ap.add_argument('--axes',type=str,default='1,3')
 ap.add_argument('--misplace',action='store_true')
 ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
 args=ap.parse_args();axes=tuple(map(int,args.axes.split(',')))
 if not 1<=len(axes)<=2 or len(set(axes))!=len(axes)or any(i not in (1,2,3)for i in axes):
  ap.error('选择一条或两条不同的轴，例如 3 或 1,3')
 torch.set_num_threads(3)
 net,student=load(args.device)
 z=torch.as_tensor(np.load(DIR/'wrist80_first19.npz')['x'],device=args.device,dtype=torch.float)
 # The 16 windows are processed as a batch, independently. No attention or normalization crosses examples.
 ix=torch.arange(16,device=z.device)[:,None]+torch.arange(3,device=z.device)
 forecasts,signs,addresses=query(net,student,z[ix],axes,args.misplace)
 # Scoring is the first use of each window's observed successor.
 errors=score(forecasts,z[3:19]).cpu().numpy()
 e=errors[args.window]
 def label(i):
  return '，'.join(f'轴{axis}'+('正向'if s>0 else '负向')for axis,s in zip(axes,signs[i]))
 print('DROID 腕部视角，第 80 条轨迹，窗口',args.window)
 print('第 5 轮的 32 个位置，按 0 到 143 编号')
 print(' '.join(map(str,addresses[args.window].tolist())))
 for k in range(len(e)):print(label(k),'   预测误差',format(float(e[k]),'.9f'))
 print('根据已经到达的后继观测，读出',label(int(e.argmin())))
 print('离线结果。没有发送实体动作。')
if __name__=='__main__':run()
