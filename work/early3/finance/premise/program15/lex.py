import numpy as np,re
from discover import *
def read():
 with open('vectors.bin','rb')as f:
  n,d=map(int,f.readline().split());V=np.empty((n,d),'f');words=[]
  for j in range(n):
   w=bytearray()
   while (b:=f.read(1))!=b' ':
    if not b:raise EOFError
    w+=b
   words.append(w.strip().decode('utf8'));V[j]=np.frombuffer(f.read(4*d),'<f4')
 V=norm(V.T).T
 return words,V
seeds='金融 股市 市场 行情 价格 走势 收益 波动 幅度 风险 趋势 变化 近期 短期 连续 偏离 极端 稳定 反复 震荡 转折 加速 缓慢 频繁 差异 规律 分布 突然 积累 反转'.split()
def run():
 W,V=read();index={w:i for i,w in enumerate(W)}
 keep=[i for i,w in enumerate(W)if re.fullmatch('[一-龥]{2,5}',w)]
 refs='剧烈 波动 动荡 震荡 震荡 加剧 大幅 猛烈 高企 平静 稳定 平稳 温和 平缓 低迷 微小 狭窄 上涨 下跌 下滑 上升 增长 下降'.split()
 ix=[index[w]for w in seeds if w in index]
 scores=V[keep]@V[ix].T
 choice=[];rows=[]
 for row in np.argsort(-scores,axis=0)[:50]:
  for i,j in enumerate(row):
   if keep[j]not in choice:
    choice.append(keep[j]);rows.append(dict(word=W[keep[j]],seed=W[ix[i]],cos=scores[j,i]))
    if len(choice)==480:break
  if len(choice)==480:break
 E=V[choice];words=np.array(W)[choice]
 c=norm(ar(km(T(E),60,151)).T).T;group=(E@c.T).argmax(1)
 direct=[]
 for j in range(len(c)):
  s=np.where(group==j)[0];direct.append('/'.join(words[s[np.argsort(-(E[s]@c[j]))]][:5]))
 for j,r in enumerate(rows):r.update(group=group[j])
 np.savez('lex.npz',E=E,words=words,c=c,group=group,labels=direct,refs=[w for w in refs if w in index],R=V[[index[w]for w in refs if w in index]])
 save('words',rows)
 print(len(ix),len(choice),len(set(group)));print(' '.join(direct))
if __name__=='__main__':run()
