"""Regenerate the two-ball explorer from the public frozen checkpoints, using NumPy."""
from pathlib import Path
import os, sys, json, csv, base64

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'control'))
from replay import make, dense, discover, deploy, compile_program, learn, unit, sensor
from word_source import produce
import numpy as np

N_SHOW = 8
MODES = ['main', 'toggle', 'noA', 'noB']
control = root/'control'
out = root/'docs'/'motion'
out.mkdir(exist_ok=True)

def pack(x):
    return base64.b64encode(np.asarray(x, dtype='<f4').tobytes()).decode('ascii')

def run(seed):
    camera, calibration, (g, t, x), secret = make(seed)
    order, _, velocities, event, names = secret
    axes = np.load(control/'weights'/'axes.npz')[str(seed)]
    assert np.allclose(axes @ axes.T, np.eye(2))
    model = dense(control/'weights'/f'{seed}.npz')
    bank = discover({k:v for k,v in camera.items() if k != 'held'},model)
    trace = learn(seed,model,bank,calibration,1)[0]
    code = trace['code']
    saved = control/'retrained'/str(seed)
    with (saved/'translation.csv').open(encoding='utf-8-sig',newline='') as f:
        table = list(csv.DictReader(f))
    assert code == [int(row['predicted_code']) for row in table]
    assert all(row['correct']=='1' for row in table)
    # Compile and execute first. Only then use the scoring key to index the visualization.
    memory = compile_program(seed,bank,code,g,t)
    reply, _ = deploy(model,memory,x)
    coord = (x[:,:,:,1,:]-x[:,:,:,0,:]) @ axes.T
    canonical = velocities @ axes.T
    label = np.linalg.norm(coord[:,:,:,None]-canonical,axis=-1).argmin(-1)
    assert np.array_equal(np.sort(label,axis=2),np.broadcast_to(np.arange(30),label.shape))
    perm = np.argsort(label,axis=2)
    p = np.arange(len(x))[:,None,None]
    ij = (p,perm[:,0,:,None],perm[:,1,None,:])
    target = velocities[event]
    ground = event[ij]
    mask, rules = produce()
    mask, rules = mask[64:,0,:],rules[64:,0,:,:]
    assert np.array_equal(ground,rules[p,mask[:,:,None],np.arange(30)])
    expected = {v['mode']:v for v in json.loads((saved/'metrics.json').read_bytes())['execution']}
    results = {}
    for mode in MODES:
        v = reply[mode+'_0']
        err = np.linalg.norm(v-target,axis=-1)
        ok = err<=0.1
        assert int(ok.sum()) == expected[mode]['items']
        assert int(ok.all((1,2)).sum()) == expected[mode]['programs']
        data = np.concatenate([v[ij] @ axes.T,err[ij][...,None]],axis=-1)
        results[mode] = pack(data[:N_SHOW])
    address=[code.index(int(i)) for i in order]
    states=[[a,code[a],int(table[a]['count'])] for a in address]
    readings=coord[np.arange(len(x))[:,None,None],np.arange(2)[None,:,None],perm]
    info=dict(states=states,inputs=pack(readings[:N_SHOW]),masks=mask[:N_SHOW].tolist(),
              rules=rules[:N_SHOW].tolist(),results=results)
    (out/f'{seed}.js').write_text('MOTION['+str(seed)+']='+json.dumps(info,separators=(',',':'))+';\n',encoding='utf8',newline='\n')
    print(seed,'verified all 128 programs',flush=True)

if __name__=='__main__':
    for seed in range(6201,6209):
        run(seed)
