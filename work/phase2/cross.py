"""E5 controlled replay. The same two predicates and same AND program on
three independently trained backends. No real crash, speech annotation or
inferred physical law is claimed. Each unit gets paired counterfactuals.
"""
from pathlib import Path
import numpy as np
import sound

NAMES = ('cross_audio','cross_finance','cross_motion')
PROGRAM = ['periodic','break']
SEED = 92013


def _audio(part, rng):
    folders = sorted(d for d in Path('data/aishell').glob('*')
                     if d.is_dir() and any(d.glob('*.wav')))
    # Keep the same speaker holdout as the independent speech benchmark.
    np.random.default_rng(sound.SEED).shuffle(folders)
    folders = folders[:40]
    n = len(folders)//5
    if n < 2:
        raise ValueError('Insufficient AISHELL speakers')
    split = (folders[2*n:], folders[n:2*n], folders[:n])[part]
    for folder in split:
        files = sorted(folder.glob('*.wav'))[:60]
        rng.shuffle(files)
        for f in files[:(30,45,45)[part]]:
            x = sound._read(f, rng)
            if x is None:
                continue
            size = int(rng.integers(10, 20)) * sound.HOP
            # Avoid looping an empty packet, never inspect any names/labels.
            i = rng.integers(len(x)-size+1, size=5)
            motif = max([x[j:j+size] for j in i], key=np.std)
            rep = np.resize(motif, len(x))
            floor = rng.standard_normal(len(x)).astype('f')*.013
            a, b = (sound._unit(u) + floor for u in (x,rep))
            j = int(rng.integers(79,105))*sound.HOP
            shock = np.zeros_like(a)
            shock[j:j+1120] = rng.standard_normal(1120)*rng.uniform(2,4)
            arms = (a, a+shock, b, b+shock)[:4 if part==2 else 3]
            yield np.stack([sound._unit(u) for u in arms]), folder.name, f.stem


def _finance(part, rng):
    with np.load('findata.npz') as src:
        dates = src['dates'].astype('int64')
        returns = src['x'].astype('f')
    year = dates//10000
    lo,hi = ((1990,2009),(2010,2014),(2015,2024))[part]
    ix = np.flatnonzero((year>=lo)&(year<=hi))
    if len(ix)<150 or not np.isfinite(returns[ix]).all():
        raise ValueError('Expected daily observations from 1990 to 2024')
    for s in range(0, len(ix)-80+1, 7):
        loc = ix[s:s+80]
        a = returns[loc].copy()
        d = int(rng.integers(10,18))
        i = int(rng.integers(len(a)-d+1))
        b = np.tile(a[i:i+d], (9,1))[:len(a)]
        noise = rng.standard_normal(a.shape).astype('f')*.025
        a, b = a+noise, b+noise
        # Controlled common-mode shock scaled only from the past prefix.
        shock = np.zeros_like(a)
        j = int(rng.integers(53,74))
        shock[j:j+2] = (rng.choice([-1,1])*rng.uniform(5,9)
                         *a[:44].std(0)*rng.uniform(.65,1.35,a.shape[1]))
        yield (np.stack((a,a+shock,b,b+shock))[:4 if part==2 else 3],
               str(year[loc[-1]]), str(dates[loc[0]]))


def _motion(part, rng):
    # Three independent axes. x'' + 2 beta x' + w^2 x = force.
    # Analytic damped transition between impulsive external kicks.
    for i in range((700,320,360)[part]):
        w = 2*np.pi/rng.uniform(11,19)
        beta = rng.uniform(.002,.012)
        k = np.sqrt(w*w-beta*beta)
        c,s = np.cos(k), np.sin(k)/k
        A = np.exp(-beta)*np.array([[c+beta*s, s], [-w*w*s,c-beta*s]])
        state = np.tile(rng.normal(size=(1,3,2)),(4,1,1))
        state[:,:,1] *= w
        drive = rng.normal(size=(96,3))*w*rng.uniform(.35,.55)
        j = int(rng.integers(64,88))
        impulse = rng.choice([-1,1],size=3)*w*rng.uniform(5,9)
        out = np.empty((4,96,6),'f')
        for t in range(96):
            state[:2,:,1] += drive[t]
            if t==j:
                state[1::2,:,1] += impulse
            out[:,t] = state.reshape(4,6)
            state = state @ A.T
        out += rng.standard_normal((1,96,6))*.012
        uid = f"motion{part}_{i:04d}"
        yield out[:4 if part==2 else 3], uid, uid


def _part(name, part):
    generator = (_audio,_finance,_motion)[NAMES.index(name)]
    rng = np.random.default_rng(SEED+10*NAMES.index(name)+part)
    blocks, groups, keys = [], [], []
    batch = []
    def flush():
        x = np.concatenate(batch)
        blocks.append(sound._encode(x) if name=='cross_audio' else x)
        batch.clear()
    for variants, group, key in generator(part,rng):
        batch.append(variants)
        groups.append(group)
        keys.append(key)
        if len(batch)==12:
            flush()
    if batch:
        flush()
    x = np.concatenate(blocks)
    order = rng.permutation(len(x))
    return x[order], np.array(groups), keys, order


def _describe(x):
    # Uniform continuous dictionary for all three backends. The temporal
    # ordering of the two observations is a human prior, not a learned name.
    end = int(.6*x.shape[1])
    past = x[:,:end]
    scale = past.var(1).mean(1)+1.e-6
    diff = np.diff(x, axis=1)
    mag = np.sqrt(np.mean(diff**2,axis=2))
    novelty = np.mean((x-past.mean(1,keepdims=True))**2,axis=2)
    delays = np.stack([((past[:,k:]-past[:,:-k])**2).mean((1,2))/scale
                       for k in range(8,23)],axis=0)
    return {
        'periodic': -delays.min(0),
        'break': np.max(mag[:,end:],axis=1)/np.sqrt(scale),
        'spread': np.sqrt(scale),
        'flux': mag[:,:end-1].mean(1),
        'drift': np.mean(x[:,-10:]-x[:,:10],axis=(1,2)),
        'tail_level': np.mean(novelty[:,end:],axis=1),
        'roughness': np.mean(np.abs(np.diff(diff,axis=1)),axis=(1,2)),
        'dispersion': mag.std(1),
    }


def prepare_one(name):
    train, gt, kt, _ = _part(name,0)
    cal, gc, kc, _ = _part(name,1)
    test, ge, ke, idx = _part(name,2)
    assert not (set(kt)&set(kc) or set(kt)&set(ke) or set(kc)&set(ke))
    assert not (set(gt)&set(gc) or set(gt)&set(ge) or set(gc)&set(ge))
    words = _describe(cal)
    ref = _describe(test)
    a,b = (idx%4)//2, idx%2
    assert set(idx%4)=={0,1,2,3}
    detail = {
        'cross_audio':'AISHELL speaker holdout, waveform motif replay plus a later noise burst, log-Mel input. Same speech corpus as sound, not an independent replication.',
        'cross_finance':'Real daily series with replayed 10-17 day motif and artificial common shock. Chronological 1990-2009 / 2010-2014 / 2015-2024. Within splits 80-day windows overlap at stride seven. Groups are end years.',
        'cross_motion':'Damped oscillator trajectories. Regular damped motion versus irregular external driving. Late impulsive velocity kick. Disjoint simulated systems.',
    }
    return dict(name=name, train=train, cal=cal, test=test,
                cal_words=words, program=PROGRAM.copy(),
                cal_controls={k:words[k] for k in PROGRAM},
                controls={k:ref[k] for k in PROGRAM},
                truth={'periodic':a,'break':b,'program':a*b},
                groups=ge[idx//4],rate={k:1/3 for k in PROGRAM},
                meta=dict(seed=SEED+10*NAMES.index(name),source=detail[name],
                          design='Controlled recurrence followed by disruption. No joint treatment at fit/calibration. Paired 2x2 test. Labels describe interventions, not natural world laws. Human dictionary includes temporal order.',
                          units=[len(kt),len(kc),len(ke)],
                          test_unit_names=ke,test_unit_index=(idx//4).tolist()))


def prepare():
    return [prepare_one(name) for name in NAMES]
