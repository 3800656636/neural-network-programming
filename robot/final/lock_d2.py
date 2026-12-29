"""Freeze ranking code before viewing individual examples, and seal predictions separately."""
from registry import *
import sys
def seal(name,files):
 d={str(f.as_posix()):sha(f)for f in sorted(files)}
 lock=P/f'lock_{name}.json'
 if lock.exists():assert read(lock)==d
 else:save(lock,d)
 print(name,len(d),sha(lock),flush=True)
def declare():
 for k,v in read(P/'lock_real.json').items():assert sha(Path('final')/k)==v
 lib=[Path('final')/k for k in ('lock_d2.py','cross_hold.py','fetch_droid.py','droid_extra.py','real_index.py','real_bind.py','holding.py','windows.py','families.py','paired.py','plan/droid_new.md','plan/lock_real.json','plan/independent.json','plan/independent_meta.json','plan/fresh_droid.json','plan/episodes_fit.json','model/droid_ep.json','model/droid_wrist.json')]
 lib.extend(Path(k)for k in ['lab/memory/C.pt','lab/field.py','machine.py','lab/models.py','weights/project.pt','weights/encoder.pt'])
 lib.extend((D/'droid2').glob('*.json'))
 lib.extend((D/'review').glob('blind_*.jpg'))
 assert len(list((D/'review').glob('blind_*.jpg')))==40
 seal('d2_method',lib)
def outputs():
 f=[R/f'prospective_{k}.json'for k in ['cam','hand']]+[M/f'cbind_{k}.json'for k in ['cup','pan','ep','wrist']]
 seal('d2_prediction',f)
if __name__=='__main__':
 declare()
 if 'scored'in sys.argv:outputs()
 if 'blind'in sys.argv:seal('d2_blind',[P/'blind_review.tsv'])

