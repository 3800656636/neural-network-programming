from stats36 import *
o=Path('lex2')
# Seven archived expressions remain available with their original 200D vectors.
old=np.load('../program25/PushT_hybrid_25.npz')
new=['保持接触','短触即离','延后接触','全程避开','强推','轻推','持续远推','接触后减弱','先弱后强','横向掠过','顺势前推','反向回撤','向左偏推','向右偏推','固定响应','动作敏感','场景敏感','稳定交互']
gloss=['保持 持续 接触 连续','接触 短暂 脱离 分离','稍后 后续 碰到 接触','始终 避开 远离 分离','强烈 大力 推动 远','轻微 轻轻 推动 小','持续 连续 远距离 推进 推动','接触 减弱 减小 衰减','轻微 后来 增强 增大','横向 掠过 擦过 偏转','前进 向前 推进 推动','反向 后退 回撤 远离','向左 左侧 偏转 推动','向右 右侧 偏转 推动','固定 静止 背景 稳定','动作 运动 变化 敏感','场景 环境 背景 变化','稳定 接触 交互 持续']
def unit(a):return a/np.linalg.norm(a,axis=-1,keepdims=True).clip(1e-9)
def main():
 keep=set(' '.join(gloss).split());vs={}
 with open('../finance/premise/program15/vectors.bin','rb')as f:
  n,d=map(int,f.readline().split());assert d==200
  for _ in range(n):
   x=bytearray()
   while (b:=f.read(1))!=b' ':
    if not b:raise EOFError()
    x+=b
   w=x.strip().decode();v=f.read(4*d)
   if w in keep:vs[w]=np.frombuffer(v,'<f4')
 found=[[t for t in g.split()if t in vs]for g in gloss]
 print(list(zip(new,found)))
 emb=np.stack([unit(unit(np.stack([vs[t]for t in l])).mean(0))for l in found])
 names=old['names'].tolist()+new
 np.savez(o/'vocab.npz',names=names,gloss=['']*7+[' '.join(t)for t in found],vectors=np.vstack([old['vectors'],emb]))
if __name__=='__main__':main()
