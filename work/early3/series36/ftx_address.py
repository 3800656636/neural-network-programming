from ftx_run import *
@torch.inference_mode()
def main():
 net,reader,comp,d=modules();mx,my=d['mx'],d['my']
 rows=[]
 for k in range(24,216,8):
  x=T(np.load(out/f'd{k}.npz')['v']);v=x[1]
  forms=[x[0],v,mx+(v-my)@d['back'],mx+(v-my),mx+(v-my)@d['backsh']]
  subset=[]
  for j in [2,1]:
   h=[program(comp,z,j) for z in forms]
   r=[]
   for y in h[1:]:
    item=[]
    for b in [h[0],h[0].view(8,8,-1).roll(1,1).reshape_as(y)]:
     x1=(b.square().sum(-1)>0);x2=(y.square().sum(-1)>0)
     ov=(x1&x2).sum((1,2))/12
     cosine=torch.nn.functional.cosine_similarity(b.flatten(1),y.flatten(1))
     item.append(ar(torch.stack([ov,cosine],1)))
    r.append(np.stack(item,1))
   subset.append(np.stack(r,1))
  rows.append(np.stack(subset,1))
 scores=np.concatenate(rows)
 np.save(out/'addr_control.npy',scores)
 for name,row in zip(['push','brief'],scores.mean(0)):print(name,row.round(4),flush=True)
if __name__=='__main__':main()
