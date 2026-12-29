from pathlib import Path
import numpy as np
D=Path('../finance/premise/program15/vectors.bin')
def w2v(words,strict=False):
 keep=set(words);out={}
 with D.open('rb')as fp:
  n,d=map(int,fp.readline().split())
  for _ in range(n):
   x=bytearray()
   while (b:=fp.read(1))!=b' ':
    if not b:raise EOFError()
    x+=b
   w=x.strip().decode();v=fp.read(4*d)
   if w in keep:out[w]=np.frombuffer(v,dtype='<f4').copy()
 if strict and keep-set(out):raise ValueError(keep-set(out))
 return out
def norm(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-9)
terms={
 '右':'向右 右方 右边 右侧 右 右移 往右 右转',
 '左':'向左 左方 左边 左侧 左 左移 往左 左转',
 '上':'向上 上方 上边 上面 上 上移 往上 上升',
 '下':'向下 下方 下边 下面 下 下移 往下 下降',
 '慢':'缓慢 慢速 低速 慢 缓缓 慢慢 减速',
 '快':'迅速 快速 高速 快 急速 加快 加速',
 '移动':'移动 行进 前进 运动 走 位移',
 '停止':'静止 停止 不动 暂停 停 静态',
 '翻转':'逆转 反向 倒退 反转 翻转 转向',
 '旋转':'旋转 旋动 转动 旋 转向 旋转运动',
 '靠近':'碰撞 接触 靠近 贴近 触及',
 '分开':'分离 分开 远离 离开 脱离',
 '重复':'重复 循环 再次 再',
 '相同':'相同 相似 同样 一样',
 '不同':'不同 相反 有别 差异',
 '亮':'明亮 亮 光明 亮度 光亮',
 '暗':'暗 暗淡 黑暗 昏暗',
 '细长':'长 细 细长 纤细',
 '弯曲':'弯 弯曲 曲线 弧线',
 '柔软':'柔软 柔 软 软弱',
 '尖锐':'尖锐 尖 锋利',
 '边缘':'边缘 边界 外围 外侧',
 '纹理':'纹理 纹路 花纹 条纹',
 '毛发':'毛发 皮毛 毛 毛皮 绒毛',
 '羽毛':'羽毛 鸟羽 羽 翅膀',
 '眼睛':'眼睛 眼 眼球',
 '尾巴':'尾巴 尾 尾部',
 '头部':'头部 脑袋 头',
 '爪子':'爪子 爪 脚爪',
 '腿':'腿 足 脚 肢体',
 '水':'水 海水 河水 湖水',
 '背景':'背景 环境',
}
def bank():
 db=w2v(' '.join(terms.values()).split())
 for k,x in terms.items():print(k,[w for w in x.split()if w in db])
 keys=list(db);np.savez_compressed('data/cnvectors.npz',keys=keys,x=np.stack(list(db.values())))
if __name__=='__main__':bank()
