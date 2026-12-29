"""NumPy reimplementation of the frozen sensor and the two consecutive, soft program reads."""
import numpy as np
def unit(x):
 return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)
def sigmoid(x):return 1/(1+np.exp(-x))
def softmax(x):
 x=np.exp(x-x.max(axis=-1,keepdims=True))
 return x/x.sum(-1,keepdims=True)
def affine(x,d,k):return x@d[k+'.weight'].T+d[k+'.bias']
def mlp(x,d,k):
 x=affine(x,d,k+'.0')
 return affine(x*sigmoid(x),d,k+'.2')
def gate(c,h,d):return h+(c-h)*sigmoid(affine(np.concatenate([c,h],-1),d,'gate'))
def execute(code,d):
 p=code.reshape(-1,3,24)
 h=np.zeros_like(p[:,0])
 for j in range(3):h=gate(p[:,j],h,d)
 return mlp(h,d,'out')
def sensor(x,d):
 z=mlp(x[:,1]-x[:,0],d,'encoder')
 h=np.zeros_like(z)
 states=[]
 for j in range(3):
  c=mlp(np.concatenate([z,h],-1),d,'prop')
  c=(c-c.mean(-1,keepdims=True))/np.sqrt(c.var(-1,keepdims=True)+1.e-5)
  c=c*d['prop.3.weight']+d['prop.3.bias']
  states.append(c)
  h=gate(c,h,d)
 return np.stack(states,1)
def dictionary(program):
 names=sorted({w.split('则')[0][1:]for w in program['correct'][0].ravel()})
 assert len(names)==8
 rules=np.array([[[names.index(w.split('则')[1])for w in sorted(l)]for l in program]for program in program['correct']],dtype=np.int16)
 test=np.array([np.isin(names,r)for r in program['groups']],dtype=np.int16)
 return names,test,rules
def compile_book(d,address,g,rule):
 key=d['key'][address];bank=d['write'][address]
 first=np.broadcast_to(key[None],(len(g),8,72))
 flags=(g[:,:,None]*2-1).astype('f')
 second=np.concatenate([np.tile(key,(2,1)),np.repeat(np.array([-1.,1.],'f'),8)[:,None]],1)
 second=np.broadcast_to(second[None],(len(g),16,73))
 value=bank[rule.reshape(-1,16)]
 return [first,flags,second,value]
def infer(p,mem,d,mask=(1.,1.),scale=None):
 if scale is None:scale=d['scale']
 first,flags,second,value=mem
 q=unit(p.reshape(-1,2,72))
 a=q[:,:1]*mask[0]
 att=softmax((a@first.swapaxes(1,2))*scale)
 b=np.concatenate([q[:,1:2]*mask[1],att@flags],2)
 w=softmax((b@second.swapaxes(1,2))*scale)
 return execute(w@value,d),execute(p[:,1],d)
def dense(path):
 with np.load(path)as f:return dict(f)

