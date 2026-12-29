"""Speech-channel faults on actual AISHELL utterances, with speaker holdout.

These labels denote *inserted* faults, not clinical disfluency, natural events
or speaker identity. No label, timing, source identity or clean reference is
an input to the predictor. The word dictionary is a specified DSP prior.
"""
from pathlib import Path
import hashlib
import wave
import numpy as np

SR, WIN, HOP, NFFT, T, D = 16000, 400, 160, 512, 120, 64
LENGTH = WIN + HOP * (T-1)
HANN = np.hanning(WIN).astype('f')
FREQ = np.fft.rfftfreq(LENGTH, 1 / SR)
SEED = 650621


def _bank():
    bins = np.fft.rfftfreq(NFFT, 1 / SR)
    edge = 700 * np.expm1(np.linspace(np.log1p(45/700), np.log1p(7700/700), D+2))
    slope = (bins[:, None] - edge[:-1]) / np.diff(edge)
    weights = np.minimum(slope[:, :-1], 1 - slope[:, 1:]).clip(min=0)
    return (weights / weights.sum(0)).astype('f'), edge[1:-1]


BANK, HZ = _bank()


def _read(path, rng):
    with wave.open(str(path), "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, SR):
            raise ValueError(f"{path} expected mono PCM16 at 16 kHz")
        x = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype('f') / 32768
    if len(x) < LENGTH:
        return None
    # Prefer speech to pauses. Choose the crop once, before generating any arm.
    starts = rng.integers(len(x)-LENGTH+1, size=5)
    p = np.cumsum(np.r_[0., x*x], dtype=np.float64)
    i = starts[(p[starts+LENGTH] - p[starts]).argmax()]
    x = x[i:i+LENGTH].copy()
    x -= x.mean()
    return x if x.std() > 1e-5 else None


def _unit(x):
    return x / max(float(np.sqrt(np.mean(x*x))), 1e-8)


def _variants(x, rng, test):
    # A repeated buffer spans 320 to 560 ms. Its first sample need not
    # coincide with a frame boundary. The filter is applied after the loop.
    lag = int(rng.integers(8, 15)) * HOP
    i = int(rng.integers(HOP*6, LENGTH - lag*4 - HOP*6))
    frozen = x.copy()
    frozen[i:i+4*lag] = np.tile(x[i:i+lag], 4)
    fc = rng.uniform(2300, 3300)
    lowpass = .5 + .5*np.cos(np.pi*np.clip((FREQ-fc)/500, 0, 1))
    floor = rng.standard_normal(LENGTH).astype('f') * 10**(-rng.uniform(38, 48)/20)
    variants = []
    for w in (x, frozen):
        variants.append(_unit(_unit(w)+floor))
        if w is x or test:
            lp = np.fft.irfft(np.fft.rfft(w)*lowpass, n=LENGTH).astype('f')
            variants.append(_unit(_unit(lp)+floor))
    return np.stack(variants)


def _encode(waves):
    frames = np.lib.stride_tricks.sliding_window_view(waves, WIN, axis=-1)[:, ::HOP]
    spectrum = np.fft.rfft(frames * HANN, n=NFFT, axis=-1)
    power = np.square(np.abs(spectrum)).astype('f')
    e = (power.reshape(-1, power.shape[-1]) @ BANK).reshape(-1, T, D)
    return np.log(e + 1e-7).astype('f')


def _dictionary(z):
    # No source pairs or injection parameters. Compare local log spectra
    # across a broad delay range. The other scores characterize spectral
    # shape and modulation and remain in the vocabulary as alternatives.
    e = np.exp(z)
    energy = e.mean(2)
    avg = e.mean(1)
    pdf = avg / avg.sum(1, keepdims=True)
    env = np.log(energy+1e-7)
    flux = np.mean(np.abs(np.diff(z, axis=1)), axis=2)
    local = []
    for k in range(5, 21):
        delta = np.mean(np.abs(z[:, k:] - z[:, :-k]), axis=2)
        smooth = np.cumsum(np.pad(delta, ((0,0),(1,0))), axis=1, dtype='d')
        local.append(((smooth[:, 18:] - smooth[:, :-18])/18).min(1))
    return {
        'repeat': -np.min(local, axis=0),
        'bandlimit': -z[:, :, HZ > 4200].mean((1,2)),
        'centroid': (pdf * HZ).sum(1),
        'flux': flux.mean(1),
        'transient': flux.max(1),
        'entropy': -(pdf*np.log(pdf+1e-12)).sum(1),
        'modulation': env.std(1),
        'lowband': z[:, :, HZ < 400].mean((1,2)),
    }


def _build(paths, rng, test=False):
    blocks, batch, ids = [], [], []
    for file in paths:
        x = _read(file, rng)
        if x is None:
            continue
        batch.append(_variants(x, rng, test))
        ids.append(file)
        if len(batch) == 12:
            blocks.append(_encode(np.concatenate(batch)))
            batch.clear()
    if batch:
        blocks.append(_encode(np.concatenate(batch)))
    if len(ids) < 20:
        raise ValueError("Need >=20 valid speech sources per split")
    values = np.concatenate(blocks)
    order = rng.permutation(len(values))
    return values[order], ids, order


def prepare():
    root = Path("data/aishell")
    speakers = sorted(d for d in root.glob('*') if d.is_dir() and any(d.glob("*.wav")))
    rng = np.random.default_rng(SEED)
    rng.shuffle(speakers)
    speakers = speakers[:40]
    if len(speakers) < 10:
        raise ValueError(f"Need >=10 AISHELL speakers, found {len(speakers)}")
    n = len(speakers)//5
    split = speakers[2*n:], speakers[n:2*n], speakers[:n]
    def files(dirs):
        return [p for d in dirs for p in sorted(d.glob('*.wav'))[:60]]
    tr, a, _ = _build(files(split[0]), rng)
    ca, b, _ = _build(files(split[1]), rng)
    te, c, idx = _build(files(split[2]), rng, test=True)
    # Truth inferred solely from the fixed 2-by-2 generator design.
    repeat = (idx % 4) // 2
    band = idx % 2
    words = {}
    for block in np.array_split(ca, max(1, len(ca)//60)):
        for key, v in _dictionary(block).items():
            words.setdefault(key, []).append(v)
    control_keys = ['repeat', 'bandlimit']
    held = [_dictionary(block) for block in np.array_split(te, max(1, len(te)//60))]
    return [dict(
        name="sound", train=tr, cal=ca, test=te,
        cal_words={k: np.concatenate(v).astype('f') for k,v in words.items()},
        cal_controls={k: np.concatenate(words[k]).astype('f') for k in control_keys},
        controls={k: np.concatenate([d[k] for d in held]).astype('f') for k in control_keys},
        truth={'repeat': repeat, 'bandlimit': band, 'program': repeat*band},
        program=['repeat', 'bandlimit'], rate={'repeat': 1/3, 'bandlimit': 1/3},
        groups=np.array([p.parent.name for p in c])[idx//4],
        meta=dict(
            source='AISHELL mono PCM, independent speakers',
            design='RMS-matched paired channel faults. Training and calibration: intact or single fault. Test: 2x2 variants per utterance including unseen conjunction. Truth denotes insertions, not natural speech semantics.',
            dictionary='Human specified spectral and recurrence descriptors on calibration only.',
            seed=SEED, speakers=[[p.name for p in dirs] for dirs in split],
            utterances=[len(a),len(b),len(c)], test_utterance_index=(idx//4).tolist(),
            test_utterances=[p.stem for p in c],
            files_sha256=hashlib.sha256('\n'.join(map(str, a+b+c)).encode()).hexdigest()
        )
    )]
