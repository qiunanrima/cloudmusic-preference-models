"""Check archive compatibility and batch stability on a stratified holdout sample."""
import numpy as np
import torch
from scipy.stats import spearmanr

from benchmark_window_rerank import scorer
from compare_diffusion_errors import october_inputs
from export_128k_comparison import ROOT
from msclap_audio import AudioEmbedder, unit_rows


def main():
    names, labels, archived, scores = october_inputs()
    rng = np.random.default_rng(731)
    selected = np.concatenate([rng.choice(np.flatnonzero(labels == label), 8, replace=False)
                               for label in (True, False)])
    paths = [ROOT / name for name in names[selected]]
    encoder = AudioEmbedder(device="cuda")
    waves = []
    hook = encoder.model.register_forward_pre_hook(lambda _, args: waves.append(args[0].detach().cpu()))
    try:
        kept, legacy, failures = encoder.embed_files(paths, batch_size=8)
    finally:
        hook.remove()
    assert not failures and kept == list(map(str, paths))
    wave = torch.cat(waves)
    assert wave.shape == (16, 308700)
    original = torch.backends.cudnn.allow_tf32
    assert original
    try:
        torch.backends.cudnn.allow_tf32 = False
        outputs = []
        with torch.inference_mode():
            for size in (1, 8):
                outputs.append(unit_rows(torch.cat([encoder.model(b.cuda())[0].cpu()
                                                     for b in wave.split(size)]).numpy()))
    finally:
        torch.backends.cudnn.allow_tf32 = original
    a, b = outputs
    ref = archived[selected]
    compute = scorer("RelativeDiff", torch.device("cuda"))
    np.testing.assert_allclose(compute(ref), scores[selected], rtol=0, atol=1e-6)
    for name, pair in (("default8 vs archive", (legacy, ref)), ("full1 vs full8", (a,b)),
                       ("full1 vs archive", (a, ref))):
        cos = (pair[0]*pair[1]).sum(axis=1)
        print(name, "min/median/max", np.quantile(cos, [0,.5,1]), "count above .9999", (cos > .9999).sum())
    for name, vectors in (("default8", legacy), ("full1", a), ("full8", b)):
        s = compute(vectors)
        print(name, "rho to archive and median/max abs score difference", spearmanr(s,scores[selected]).statistic,
              np.quantile(np.abs(s-scores[selected]), [.5,1]))


if __name__ == "__main__":
    main()
