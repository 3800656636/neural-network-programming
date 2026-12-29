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
def dense(path):
 with np.load(path)as f:return dict(f)
