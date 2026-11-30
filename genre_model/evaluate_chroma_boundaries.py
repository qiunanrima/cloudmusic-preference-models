"""Evaluate section placement on fixed held-out per-window scores."""
from itertools import combinations
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import roc_auc_score
from preference_data import ROOT


def profile(path):
    features = []
    with sf.SoundFile(path) as f:
        width = min(len(f), 7*f.samplerate)
        n = min(width,4096)
        freq = np.fft.rfftfreq(n, 1/f.samplerate)
        valid = (freq >= 65) & (freq <= 2000)
        pitch = np.rint(69+12*np.log2(freq[valid]/440)).astype(int)%12
        bands = np.digitize(freq,np.geomspace(65,8000,24))
        indices = np.linspace(0,width-n,32).astype(int)[:,None]+np.arange(n)
        for position in (np.arange(15)+.5)/15:
            f.seek(int(np.clip(position*len(f)-width/2,0,len(f)-width)))
            wave = f.read(width,dtype="float32",always_2d=True).mean(axis=1)
            spectrum = np.abs(np.fft.rfft(wave[indices]*np.hanning(n))).mean(axis=0)
            chroma = np.bincount(pitch,weights=spectrum[valid],minlength=12)
            tone = np.sqrt(np.bincount(bands,weights=spectrum,minlength=25))
            features.append(np.r_[chroma/max(np.linalg.norm(chroma),1e-10),
                                  tone/max(np.linalg.norm(tone),1e-10)]/np.sqrt(2))
    return np.stack(features)


def weights(lengths):
    return np.concatenate([np.full(n,1/(len(lengths)*n)) for n in lengths])


def spectral_representatives(path):
    features = profile(path)
    return [i + (f @ f.T).sum(axis=0).argmax()
            for i, f in zip((0, 5, 10), np.split(features, 3))]


def main():
    here = Path(__file__).parent
    out = here/"outputs"
    with np.load(out/"archive_windows_20261130.npz") as d:
        files,y,groups = [d[k] for k in ("files","delta","groups")]
        names = [k for k in d.files if k not in ("files","delta","groups")]
        scores = np.stack([d[k] for k in names],axis=1)
    options = np.array([c for c in combinations(range(2,14),3) if min(np.diff([0,*c,15]))>=2])
    cuts = []
    for name in files:
        x = profile(ROOT/str(name))
        novelty = 1-(x[:-1]*x[1:]).sum(axis=1)
        cuts.append(options[np.argmax(novelty[options-1].sum(axis=1))])
    lengths = [np.diff([0,*c,15]) for c in cuts]
    w = np.stack([weights(s) for s in lengths])
    rotated = np.stack([weights(np.roll(s,1)) for s in lengths])
    uniform = scores.mean(axis=2)
    equal = scores @ weights([4,4,3,4])
    control = (scores*rotated[:,None]).sum(axis=2)
    structure = (scores*w[:,None]).sum(axis=2)
    assert np.allclose(w.sum(axis=1),1) and np.isfinite(structure).all()
    np.savez_compressed(out/"chroma_boundaries_20261130.npz",files=files,delta=y,groups=groups,
                        models=names,cuts=cuts,weights=w,uniform=uniform,equal=equal,
                        rotated=control,structure=structure)
    rng = np.random.default_rng(731)
    blocks = [np.flatnonzero(groups==g) for g in np.unique(groups)]
    draws = [np.concatenate([blocks[j] for j in rng.integers(len(blocks),size=len(blocks))])
             for _ in range(2000)]
    for j,name in enumerate(names):
        u,e,c,s = [m[:,j] for m in (uniform,equal,control,structure)]
        vals = np.column_stack((y,c,s))
        diffs = []
        for ids in draws:
            r = np.corrcoef(rankdata(vals[ids],axis=0).T)[0]
            diffs.append(r[2]-r[1])
        print(name,np.round([spearmanr(y,v).statistic for v in (u,e,c,s)],4),
              np.round(np.quantile(diffs,[.025,.975]),4), round(roc_auc_score(y>0,s),4),
              int(y[np.argsort(-s,kind="stable")[:100]].sum()),flush=True)


if __name__=="__main__":
    main()
