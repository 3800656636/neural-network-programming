from sr_lock import *
def main():
 # Language requests as seen by the reader. Policy receives no physical state labels.
 seal=np.load(root/'sealed.npz')
 pre=readpart('before',24,216);post=readpart('readback',24,216)
 txt=seal['words'].tolist()
 # For each analogue of the device, rank the 8 possible actions by readout of its *written* propositions.
 commands=[]
 for s in range(2):
  blocks=[]
  for j in range(3):
   code=seal['auto'][s,j]
   def get(k):return pre[:,s]if k==0 else post[:,s,:,k-1,:]
   trials=[get(0),get(code),get(2 if j!=2 else 3)]
   blocks.append(np.stack([a[:,:,:3].argmax(1)for a in trials],1))
  commands.append(np.stack(blocks,1))
 np.save(root/'readwrite.npy',np.stack(commands,1))
if __name__=='__main__':main()
