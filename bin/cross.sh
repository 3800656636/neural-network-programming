set -eu
cd "$E3"
python speech36.py
python - <<'PY'
import numpy as np,relate as R
from pathlib import Path
# use unpaired transition likelihood as the sole source alignment, no flow or inherited assignments
for s in range(6101,6107):
 names,d=R.read_side(s)
 a,b=[R.counts(d[k][0]) for k in ('Chinese','motion')]
 k=R.per[(b.ravel()[R.edges]@np.log(R.prob(a)).ravel()).argmax()]
 np.savez('raw/bind_rebuilt_%s.npz'%s,key=k)
 print('regenerated',s,k)
q=Path('speech_transfer.py').read_text()
assert 'cycle_{s}_shared_main' in q
Path('transfer_simple.py').write_text(q.replace('cycle_{s}_shared_main','bind_rebuilt_{s}'))
PY
python transfer_simple.py
