"""DROID assessment inventory. Sensor traces below are scoring/sampling metadata only."""
import sys
sys.path.insert(0,'lab/isolated')
import pyarrow.parquet as pq,numpy as np,av
from registry import *
root=Path('lab/real')
def data():
 q=pq.read_table(root/'robot.parquet',columns=['episode_index','frame_index','observation.state','action'])
 E,I=[q[k].to_numpy() for k in ['episode_index','frame_index']]
 S,A=[np.stack(q[k].to_numpy())for k in ['observation.state','action']]
 return E,I,S,A
def bouts(y):
 return np.flatnonzero(np.diff(np.r_[False,y,False])).reshape(-1,2).tolist()
if __name__=='__main__':
 E,I,S,A=data()
 print(S.shape,A.shape,S.min(0).round(3),S.max(0).round(3),S[:1])
 meta=pq.read_table(root/'episodes.parquet')
 print(meta.column_names[:9])
 for i in range(80,100):
  s=S[E==i];a=A[E==i]
  print(i,len(s),s[:,-1].min().round(2),s[:,-1].max().round(2),bouts(s[:,-1]>.5)[:6],bouts(a[:,-1]>.5)[:5])
