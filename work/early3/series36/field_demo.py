from field_score import *
from base64 import b64encode
from io import BytesIO
from PIL import Image
dest=Path('../../../outputs/跨环境实测');dest.mkdir(parents=True,exist_ok=True)
g,opt=data()
runs=np.load('field/arm_raw.npz')
t=points(g['y']);moved=dist(t,points(g['s'])[:,None])
def frame(a):
 f=BytesIO();Image.fromarray(a).save(f,format='PNG')
 return 'data:image/png;base64,'+b64encode(f.getvalue()).decode()
def rows():
 for k in range(0,128,8):
  x=np.load(root/f'checks_{k}.npz')['rgb'];w=np.load(root/f'white_{k}.npz')['rgb'];alt=np.load(root/f'repark_{k}.npz')['rgb'].reshape(8,3,224,224,3)
  for i,j in np.ndindex(8,3):
   u=k+i
   if moved[u,j]<5:continue
   group=[]
   for pairs in [[(0,0),(1,1),(2,2),(3,3)],[(4,0),(5,1),(6,2),(7,3)]]:
    options=[]
    for a,b in pairs:
     z=runs['tr'][u,j,a,b]
     traj=(z[:,:2]-[.466,0])*1000+256
     y=np.r_[0.,0.,(z[-1,3:5]-[.466,0])*1000+256,z[-1,5]]
     options.append(dict(d=float(dist(points(y),t[u,j])),y=y[2:].tolist(),traj=traj.round(3).tolist(),action=int(runs['actions'][u,j,a])))
    group.append(options)
   yield dict(seed=int(g['seed'][u]),j=j+1,start=g['s'][u,:5].tolist(),goal=g['y'][u,j,2:5].tolist(),m=float(moved[u,j]),x=frame(x[i,0]),ref=[frame(w[i,j+1]),frame(alt[i,j])],group=group)
examples=list(rows());assert len(examples)==257
assert sum(x['group'][0][2]['d']<=10 for x in examples)==163
html=Path('field/demo.html').read_text(encoding='utf-8-sig')
(dest/'逐场对照.html').write_text(html.replace('DATA_HERE',json.dumps(examples,separators=(',',':'))),encoding='utf-8')
