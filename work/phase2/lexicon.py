import numpy as np,torch,hashlib,json
from pathlib import Path
words={
'repeat':'Repeated short pieces of sound, packet replay or stutter.',
'bandlimit':'Muffled narrow bandwidth audio, missing high frequencies.',
'centroid':'High spectral center frequency and audio brightness.',
'flux':'Average changes in the sound spectrum over time.',
'transient':'A sudden transient audio attack.',
'entropy':'Broadly spread and noisy frequency spectrum.',
'modulation':'Variation of the amplitude envelope.',
'lowband':'Strong low frequency bass energy.',
'rare':'Unusual, locally anomalous texture inconsistent with reference material.',
'discontinuity':'A sharp local boundary between dissimilar adjacent image regions.',
'brightness':'High average brightness of an image.',
'contrast':'Strong contrast between light and dark tones.',
'grain':'Fine grain, high frequency texture details.',
'asymmetry':'Unequal texture on opposite sides.',
'warmth':'A warmer red color cast.',
'anisotropy':'Texture oriented more in one direction than another.',
'volatility':'Elevated recent daily volatility in the market.',
'decorrelation':'Instability of inter-industry correlation structure.',
'dispersion':'Different industries yield widely differing returns.',
'fall':'Persistent market decline.',
'jump':'Large abrupt daily market movement.',
'clustering':'Rapid changes in successive daily returns.',
'last_return':'High most recent daily financial return.',
'dependence':'Strong common movement across all industries.',
'periodic':'A pattern is recurring at regular intervals in the earlier signal.',
'break':'Abrupt disruption of the later signal by a sharp impulse.',
'spread':'Large variance in the early temporal signal.',
'drift':'The signal ends at a higher level than its starting point.',
'tail_level':'The late signal moves far from the early average.',
'roughness':'Large second order changes, temporal roughness.',
}
if __name__=='__main__':
 from transformers import AutoModel,AutoTokenizer
 path='data/lex'
 m=AutoModel.from_pretrained(path,local_files_only=True).eval().cuda()
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
 v=tok(list(words.values()),padding=True,return_tensors='pt').to('cuda')
 with torch.no_grad():
  z=m(**v).last_hidden_state
  z=torch.nn.functional.normalize((z*v.attention_mask[:,:,None]).sum(1),dim=1)
 np.savez('out/words.npz',**dict(zip(words,z.cpu().numpy())))
 print('language graph',z.shape,hashlib.sha256(Path('data/lex/model.safetensors').read_bytes()).hexdigest())
