"""Word graphs fixed before inspecting the new alignment trial. No paired sound-to-text data."""
import numpy as np
SPELL="zero one two three four five six seven eight nine".split()
SOUND=["Z IY R OW","W AH N","T UW","TH R IY","F AO R","F AY V","S IH K S","S EH V AH N","EY T","N AY N"]
GROUPS=["IY IH EH","AO OW UW","AH","AY EY","R W","N","S Z F TH V","T K"]
def edit(a,b,similar=None):
 costs=np.arange(len(b)+1,dtype='d')
 for i,c in enumerate(a):
  z=np.zeros_like(costs);z[0]=i+1
  for j,e in enumerate(b):
   price=0 if c==e else .5 if similar and similar[c]==similar[e] else 1
   z[j+1]=min(costs[j+1]+1,z[j]+1,costs[j]+price)
  costs=z
 return costs[-1]/max(len(a),len(b))
def graphs():
 similar={w:j for j,v in enumerate(GROUPS)for w in v.split()}
 def matrix(a,h=None):return np.array([[edit(u,v,h)for v in a]for u in a])
 return dict(sound=matrix([w.split()for w in SOUND],similar),spell=matrix(SPELL),number=abs(np.arange(10)[:,None]-np.arange(10)))
if __name__=='__main__':
 for k,d in graphs().items():
  assert np.allclose(d,d.T)
  print(k,d[0])
