"""Frozen pilot. Run from series36, for example: python lx_demo.py 保持接触 1000"""
from lx_execute import *
@torch.inference_mode()
def demo(text,seed):
 if not 1000<=seed<1256:raise ValueError("场景编号须为1000至1255")
 k=seed-seed%8;idx=seed-k
 enc,tgt,net=load();orig=digest(net)
 bg=T(np.load(P/'data/train_bg.npy'));stat=json.load(open(P/'run/split.json'))
 source=o/'fresh'/f'b{k}.npz'
 if not source.exists():raise FileNotFoundError('先用 lx_fresh.py 生成复测输入')
 d=np.load(source);a=((T(d['a'][idx])-T(stat['train_mean']))/T(stat['train_std'])).reshape(16,4,6)
 choices=[]
 for s in range(2):
  z=encode_frames(enc,d['past'][idx:idx+1,s].copy(),bg).repeat_interleave(16,0)
  j=int(command(net,compiler(s),z,a,text).item());choices.append(j)
 assert orig==digest(net)
 # Simulator is queried only after both decisions.
 y=np.load(o/'fresh'/f'j{k}.npz');old=y['old'][idx];q=y['y'][idx]
 from sr_score import center
 print('场景',seed,'指令',text)
 for s,j in enumerate(choices):
  flags=y['contact'][idx,j]
  print(('白底','格纹')[s],'选择',j,'前后三步接触次数',flags[:3].sum(),flags[3:].sum(),'物块前三步位移',round(np.linalg.norm(center(q[j])-center(old)),2))
if __name__=='__main__':demo(sys.argv[1]if len(sys.argv)>1 else '保持接触',int(sys.argv[2])if len(sys.argv)>2 else 1000)

