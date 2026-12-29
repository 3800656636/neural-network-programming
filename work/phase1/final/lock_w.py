"""Seals method, then records, then visual scoring in distinct files."""
from lock_d2 import seal
from registry import *
import sys
def declare():
 lib=[Path('final')/f for f in ['wrist_data.py','wrist_net.py','wrist_read.py','lock_w.py','score_w.py','registry.py','holding.py','cross_hold.py','plan/wrist.md','plan/wrist.json','plan/lock_d2_prediction.json','plan/lock_d2_blind.json','plan/lock_d2_method.json','plan/fresh_droid.json','plan/droid_new.md','paired.py','windows.py','model/cbind_wrist.json','model/droid_wrist.json']]
 lib += [Path(j)for j in ['lab/memory/C.pt','lab/models.py','machine.py','train.py','weights/encoder.pt','weights/project.pt','encode.py','prepare.py']]
 lib+=list((D/'droid2').glob('*.json'))
 rows=list((D/'wrist').glob('check_*.jpg'));assert len(rows)==40
 lib += rows
 seal('w_method',lib)
def prediction():
 seal('w_prediction',[R/'wrist_forecast.json',R/'wrist_training.json',R/'wrist_test_output.json',R/'wrist_bind.json',M/'wrist.pt',M/'wrist_rules.pt',D/'wrist/blind_z.npz'])
if __name__=='__main__':
 declare()
 if 'scored'in sys.argv or 'blind'in sys.argv:prediction()
 if 'blind'in sys.argv:seal('w_blind',[P/'wrist_blind.tsv'])
