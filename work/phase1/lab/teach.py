"""A local, strictly simulation-only entry point. Writes outside research logs."""
from mix import *
from datetime import datetime
def validate_program(line):
 for old,new in [('×','×'),('*','×'),('；',';'),('＋','+'),('［','['),('］',']')]:
  line=line.replace(old,new)
 words=read(L/'plan/terms.json')
 for w in ['移放','推合']:
  for alias in words[w]['aliases']:line=line.replace(alias,w)
 try:p=parse(line)
 except Exception as e:raise ValueError('语法示例  移放[+0.20×推合]；推合。强度范围为 0 至 0.45。')from e
 for w,k,aux in p:
  if w not in ['移放','推合']or aux not in ['移放','推合',None]:raise ValueError('只接受已对齐的两个动作词与词表中的别名。')
  if aux==w:raise ValueError('两项需要不同的动作词。')
 return line,p
@torch.inference_mode()
def run_demo(args):
 text,p=validate_program(args.program)
 print('仿真任务　碗入底屉并关好',flush=True)
 print('输入程序　'+text)
 key=args.model
 d=read(M/f'align_{key}.json')
 print('已对齐的匿名动作编号　',dict(zip(d['proposals'],range(len(d['proposals'])))))
 if args.parse_only:return
 torch.manual_seed(711)
 engine=Interpreter(key);sim=Rig(key)
 dest=Path('../../outputs/世界模型编程/第一阶段/我的仿真')/(datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'-'+key)
 dest.mkdir(exist_ok=False,parents=True)
 try:
  sim.send(op='reset',index=args.index,pool='official',view=args.view,show=True)
  traces=[]
  for j,cmd in enumerate(p):
   call,rec=program_step(engine,sim.images(),cmd,args.mode,not args.raw,True)
   out=sim.send(op='call',**call)
   traces.append(dict(rec,**out))
   print('第',j+1,'条 · 解码动作',call['option'],'· 混合强度',round(call['ratio'],5),'· 仿真步',out['length'],flush=True)
  result=sim.send(op='score')
  assert engine.sha==digest(engine.m)
  dump(dest/'执行.json',dict(program=text,key=key,index=args.index,view=args.view,mode=args.mode,sha=engine.sha,adapt=not args.raw,steps=traces,result=result))
  print('最后五步稳定成功'if result['stable']else '终局未稳定成功',result['last'],flush=True)
  frames=np.load(sim.root/'snaps.npy')
  pages=[Image.fromarray(frame)for frame in frames]
  pages[0].save(dest/'仿真回放.webp',lossless=True,save_all=True,append_images=pages[1:],duration=185,loop=0)
  print(dest.resolve(),flush=True)
 finally:sim.close()
if __name__=='__main__':
 cli=argparse.ArgumentParser(description='LIBERO 单次仿真。无实体设备接口。')
 cli.add_argument('--model',choices=['A','B'],default='A')
 cli.add_argument('--index',type=int,choices=range(100),default=50)
 cli.add_argument('--program',default='移放[+0.21×推合];推合')
 cli.add_argument('--mode',choices=['write','cutmix','wrong','off','direct'],default='write')
 cli.add_argument('--view',type=int,choices=[0,1,2],default=0)
 cli.add_argument('--raw',action='store_true');cli.add_argument('--parse-only',action='store_true')
 run_demo(cli.parse_args())
