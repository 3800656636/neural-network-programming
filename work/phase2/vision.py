"""Frozen DINO patch tokens on MVTec AD.  No masks or defect-specific labels in fitting.

The acquisition line (material) and a reference stock of normal samples are given.
Anonymous discovery is on top of a visual backbone.  It is not a claim that DINO's
original attention circuits themselves have been extracted.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path("data/mvtec")
WEIGHTS = Path("data/dino.pth")
MATERIALS = ("carpet", "grid", "leather", "tile", "wood")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def backbone():
    if not WEIGHTS.is_file() or WEIGHTS.stat().st_size < 1024**2:
        print("No DINO weights. Using fixed RGB patch features.", flush=True)
        return None
    import timm
    m = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=0)
    sd = torch.load(WEIGHTS, weights_only=True, map_location="cpu")
    m.load_state_dict(sd, strict=True)
    return m.eval().to(DEVICE)


def read(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS))


@torch.inference_mode()
def encode(m, paths):
    vectors, extra = [], []
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(paths), 32):
            rgb = np.stack(list(pool.map(read, paths[i:i+32])))
            a = torch.as_tensor(rgb, device=DEVICE).permute(0, 3, 1, 2).float()/255.
            l = a.mean(1)
            extra.append(torch.stack([
                l.mean((1, 2)), l.std((1, 2)),
                (l[:, :, 1:] - l[:, :, :-1]).abs().mean((1, 2)),
                (l - torch.flip(l, (-1,))).abs().mean((1, 2)),
                (a[:, 0] - a[:, 2]).mean((1, 2)),
                l.std(1).mean(1) / l.std(2).mean(1).clamp_min(1e-4)
            ], dim=1).cpu().numpy())
            if m is None:
                v = F.unfold(F.avg_pool2d(a, 2) - .5, 8, stride=8).transpose(1, 2)
            else:
                x = (a - a.new_tensor([.485,.456,.406])[None,:,None,None]) / a.new_tensor(
                    [.229,.224,.225])[None,:,None,None]
                with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE=="cuda"):
                    v = m.forward_features(x)[:, 1:].float()
            assert v.shape[1] == 196
            vectors.append(F.normalize(v, dim=-1).contiguous().cpu().numpy())
    out = np.concatenate(vectors)
    assert np.isfinite(out).all()
    return out, np.concatenate(extra)


@torch.inference_mode()
def descriptors(bank, val, extra):
    # References come from fitting images only. Each query is scored independently.
    dt = torch.float16 if DEVICE == "cuda" else torch.float32
    k = torch.as_tensor(bank.reshape(-1, bank.shape[-1]), device=DEVICE, dtype=dt).T
    q = torch.as_tensor(val, device=DEVICE)
    nn = torch.cat([1 - (b.to(dt) @ k).amax(1).float() for b in q.flatten(0,1).split(768)])
    rare = nn.reshape(len(q), -1).topk(4).values.mean(1)
    p = q.reshape(len(q), 14, 14, -1)
    a = 1 - (p[:, :-1]*p[:, 1:]).sum(-1)
    b = 1 - (p[:, :, :-1]*p[:, :, 1:]).sum(-1)
    edge = torch.cat((a.flatten(1), b.flatten(1)), 1).topk(4).values.mean(1)
    keys = ["brightness","contrast","grain","asymmetry","warmth","anisotropy"]
    return dict(rare=rare.cpu().numpy(), discontinuity=edge.cpu().numpy(),
                **dict(zip(keys, extra.T)))


def frames(dirpath):
    return sorted(p for p in dirpath.glob("*/*") if p.suffix.lower() in (".jpg",".png",".jpeg"))


def prepare():
    model = backbone()
    materials, groups, labels, codes = {}, [], [], []
    splits, words, controls = [[], [], []], {}, {}
    for i, key in enumerate(MATERIALS):
        roots = [r for r in ROOT.rglob(key) if (r/"train"/"good").is_dir()]
        if not roots:
            continue
        assert len(roots) == 1, (key, roots)
        root = roots[0]
        good = [p for p in frames(root/"train") if p.parent.name == "good"]
        test = frames(root/"test")
        assert len(good) >= 60 and len(test) >= 20, (key,len(good),len(test))
        rng = np.random.default_rng(24461+i)
        rng.shuffle(good)
        rng.shuffle(test)
        c = max(24, round(.25*len(good)))
        fit, cal = good[c:], good[:c]
        seq = fit+cal+test
        assert len(set(seq)) == len(seq)
        print("vision", key, "fit/cal/test", len(fit),len(cal),len(test),flush=True)
        a, other = encode(model, seq)
        f = len(fit)
        scores = descriptors(a[:f], a[f:], other[f:])
        for k, values in scores.items():
            ref = values[:c]
            z = (values-ref.mean())/max(float(ref.std()),1e-5)
            words.setdefault(k,[]).append(z[:c])
            if k in ("rare", "discontinuity"):
                controls.setdefault(k,[]).append(z[c:])
        # Suppress material identity using only normal training stock.
        a -= a[:f].mean((0,1), keepdims=True)
        for slot, arr in zip(splits, (a[:f],a[f:f+c],a[f+c:])):
            slot.append(arr)
        materials[key] = dict(train=f, cal=c, test=len(test), order_sha256=hashlib.sha256(
            "\n".join(p.relative_to(root).as_posix() for p in seq).encode()).hexdigest())
        groups.extend([key]*len(test))
        # Hash IDs to avoid exposing directory names to the selector.
        codes.extend(hashlib.sha256(p.relative_to(ROOT).as_posix().encode()).hexdigest()[:16] for p in test)
        labels.extend(int(p.parent.name != "good") for p in test)
    if not materials:
        raise FileNotFoundError(f"No extracted MVTec texture images under {ROOT}")
    train,cal,test = [np.concatenate(x) for x in splits]
    return [dict(name="vision", train=train, cal=cal, test=test,
                 cal_words={k:np.concatenate(v) for k,v in words.items()},
                 truth={"program":np.asarray(labels, dtype=np.int64)},
                 program=["rare","discontinuity"], rate={"rare":.2,"discontinuity":.2},
                 groups=np.asarray(groups), controls={k:np.concatenate(v) for k,v in controls.items()},
                 cal_controls={k:np.concatenate(words[k]) for k in controls},
                 meta=dict(data="MVTec AD normal-only reference, held-out official test, known material",
                           model="DINO ViT-S/16 frozen" if model is not None else "fixed RGB patch vectors",
                           weights_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() if model is not None else None,
                           materials=materials, test_ids=codes, test_target="any official defect",
                           normalization="L2; subtract per-material train mean before learned reconstruction",
                           anchors="cosine 1NN to train bank and adjacent patch dissimilarity, top 4; calibrated on normal stock",
                           selection="two high-tail conditions, nominal 20% per predicate, official truth for conjunction only"))]


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        d = prepare()[0]
        print({k:d[k].shape for k in ("train","cal","test")}, d["meta"]["materials"])
    else:
        m = backbone()
        print("vision preflight", type(m).__name__, [str(t) for k in MATERIALS for t in ROOT.rglob(k)][:8])
