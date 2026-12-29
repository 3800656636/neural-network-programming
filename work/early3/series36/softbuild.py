from softtrain import *
from private_prep import Device,snapshot
from teach_sensor import parse
torch.set_num_threads(1)
class SensorKey(nn.Module):
 def __init__(self,tr):super().__init__();self.m=tr
 def forward(self,p):
  y=self.m.mix(self.m.emb(p)+self.m.pos)
  z=F.scaled_dot_product_attention(self.m.q.expand(y.shape[0],-1,-1),self.m.att(y),y)
  return F.normalize(self.m.out(z).squeeze(1),dim=1)
class RawKey(nn.Module):
 def forward(self,p):return F.normalize(p.flatten(1),dim=1)
class TensorExecutor(nn.Module):
 def __init__(self,reader,device):
  super().__init__();self.reader=reader;self.device=device
 def forward(self,p,first,flag,second,v,scale,masks):
  # p: [N,2,3,24]. All operations below are dense and differentiable.
  qa=self.reader(p[:,0])*masks[0]
  qb=self.reader(p[:,1])*masks[1]
  a=(qa.unsqueeze(1)@first.transpose(1,2)*scale).softmax(-1)
  tag=a@flag
  query=torch.cat([qb.unsqueeze(1),tag],2)
  b=(query@second.transpose(1,2)*scale).softmax(-1)
  code=(b@v).reshape(-1,3,24)
  return self.device(code),self.device(p[:,1])
def build_memory(keys,targets,guard,rule,seed):
 # The compiler sees only the program, anonymous vocabulary and pre-trained language embeddings.
 g=torch.Generator().manual_seed(seed)
 n=len(guard);r=torch.arange(n)[:,None];h=torch.rand(n,8,generator=g).argsort(1);q=torch.rand(n,16,generator=g).argsort(1)
 first=keys[h]
 flag=(guard.float()[r,h]*2-1).unsqueeze(2)
 basic=keys.repeat(2,1);tags=torch.tensor([-1.,1.]).repeat_interleave(8).unsqueeze(1)
 second=torch.cat([basic,tags],1)[q]
 payload=targets[rule.flatten(1)[r,q]]
 return first,flag,second,payload
def config(s):
 return [v+str(n)+'r'+str(r)for v,n,r in layout()]+['centroid']
def model_memory(s,v,n,r):
 book=np.load(f'models/closed_program_{s}.npz')
 words=np.load(f'models/teach_{s}.npz')['keys']
 idx=indices(words)
 read=torch.tensor(book['key']);value=torch.tensor(book['bank']).flatten(1)
 if v=='centroid':
  reader=RawKey()
  keys=reader(read);target=value
  stats=dict(readParam=0,compilerParam=0,trainHit='',score='')
 else:
  f=torch.load(fname(s,v,n,r),map_location='cpu',weights_only=True)
  A,B=initial(s,v,n,r);m=nn.ModuleList([A,B]);m.load_state_dict(f['model'])
  m.eval().requires_grad_(False);reader=SensorKey(A)
  keys=unit(B,embedding(v,s)[idx,0])
  # All eight anonymous write candidates are available, even when only six lexical pairs were supplied.
  target=(32*keys@reader(read).T).softmax(1)@value
  stats={k:f[k]for k in ['readParam','compilerParam','score','trainHit']}
 return reader,keys,target,words,stats
def surface(q,v,n,r,s,d):
 # Optional alternative spelling of the same morphemes, unseen when the two encoders were fitted.
 if v=='centroid':return
 text=torch.load(fname(s,v,n,r),map_location='cpu',weights_only=True)
 A,B=initial(s,v,n,r);nn.ModuleList([A,B]).load_state_dict(text['model'])
 return unit(B,embedding(v,s)[q,d])
def trial(s,v,n,r):
 label=v+str(n)+'r'+str(r) if v!='centroid'else v
 tag=f'models/soft_{s}_{label}'
 reader,keys,value,words,stats=model_memory(s,v,n,r)
 frame=np.load(f'data/soft_text_{s}.npz')
 guard=torch.tensor(np.stack([np.isin(words,q)for q in frame['groups']]))
 def convert(name):
  return torch.from_numpy(parse(frame[name].reshape(-1,8),words).reshape(-1,2,8))
 seed=60192+s
 memory={}
 def store(name,a,b,code=seed,bank=keys,tgt=value):
  t=build_memory(bank,tgt,a,b,code)
  for j,x in enumerate(t):memory[name+str(j)]=x
 store('main',guard,convert('correct'))
 extra=label=='word8r0'
 if extra:
  store('reshuffle',guard,convert('correct'),seed+112)
  store('guard',~guard,convert('correct'))
  store('wrong',guard,convert('wrong'))
  store('mismatch',guard,convert('correct'),tgt=value.roll(1,0))
  for ind in [3,4]:
   kk=surface(indices(words),v,n,r,s,ind)
   d=np.load(f'models/closed_program_{s}.npz');ref=reader(torch.tensor(d['key']))
   w=(32*kk@ref.T).softmax(1)@torch.tensor(d['bank']).flatten(1)
   store('aliasA' if ind==3 else 'aliasB',guard,convert('correct'),bank=kk,tgt=w)
 net=get(s)
 machine=TensorExecutor(reader,Device(net)).eval().requires_grad_(False)
 atomicnp(tag+'.npz',**memory)
 with torch.no_grad():
  inp=[torch.zeros(12,2,3,24)]+[memory['main'+str(j)][:12]for j in range(4)]+[torch.tensor(32.),torch.ones(2)]
  t=torch.jit.freeze(torch.jit.trace(machine,tuple(inp),check_trace=False).eval())
  torch.testing.assert_close(t(*inp),machine(*inp))
  more=[u.repeat_interleave(2,0) for u in inp[:5]]+inp[5:]
  torch.testing.assert_close(t(*more),machine(*more))
  ops=sorted(set(n.kind()for n in t.inlined_graph.nodes()))
  ban={'aten::argmax','aten::argmin','aten::gather','aten::where','prim::If','prim::Loop','aten::index','aten::topk','aten::cdist'}
  assert not(set(ops)&ban)
  t.save(tag+'.pt')
  Path(tag+'.txt').write_text(str(t.inlined_graph),encoding='utf-8')
 row=dict(seed=s,version=label,tensorBytes=sum(memory['main'+str(j)].element_size()*memory['main'+str(j)][0].numel()for j in range(4)),ops=' '.join(ops),**stats)
 return row
def main():
 stats=[]
 for s in seeds:
  snapshot(s,get(s),'soft')
  for v,n,r in [*layout(),('centroid',8,0)]:
   row=trial(s,v,n,r);stats.append(row)
  dump('summary/soft_machine.csv',stats)
  print(s,row['version'],flush=True)
if __name__=='__main__':main()
