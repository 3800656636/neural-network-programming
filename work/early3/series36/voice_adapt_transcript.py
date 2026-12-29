from voice_transcript import AudioMachine,load,torch,np,Path
torch.set_num_threads(1)
@torch.inference_mode()
def run():
 for i in range(6):
  teacher=AudioMachine()
  teacher.load_state_dict(torch.load(f'models/speech_{i}.pt',map_location='cpu',weights_only=True))
  teacher.eval().requires_grad_(False)
  model=load(i)
  pred={}
  for key,w in dict(np.load(f'raw/voiceAState_{i}.npz')).items():
   h=torch.from_numpy(w.reshape(-1,48))
   y=torch.cat([teacher(model.out(q).reshape(-1,40,48)).argmax(1)for q in h.split(256)])
   pred[key]=y.numpy().reshape(w.shape[:2])
  np.savez_compressed(f'raw/voiceATranscript_{i}.npz',**pred)
  print(i,flush=True)
if __name__=='__main__':run()
