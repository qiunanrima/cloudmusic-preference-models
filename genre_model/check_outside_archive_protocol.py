"""Replay the November candidate pool with October-compatible center encodings."""
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from benchmark_window_rerank import scorer
from compare_diffusion_errors import november_inputs, october_inputs
from compare_outside_cosine import compare_auc
from export_128k_comparison import ROOT, load
from msclap_audio import AudioEmbedder


def main():
    names, labels, _, original = november_inputs()
    old_names, old_labels, old_x, _ = october_inputs()
    controls = {name: x for name, x in zip(old_names[~old_labels], old_x[~old_labels])}
    assert labels.sum() == 15 and (~labels).sum() == 1831 and set(names[~labels]) <= controls.keys()
    assert set(names[labels]).isdisjoint(old_names)
    log = load(ROOT / "ncm-playback-dl/tmp/fetch_20261129.json")["items"]
    files = {Path(row["path"]).name: Path(row["path"]) for row in log.values() if row.get("ok")}
    anchor = names[~labels][0]
    rng = np.random.default_rng(731)
    rng.choice(np.flatnonzero(old_labels), 8, replace=False)
    anchors = old_names[rng.choice(np.flatnonzero(~old_labels), 8, replace=False)]
    paths = [files[name] for name in names[labels]] + [ROOT / anchor] + [ROOT / n for n in anchors]
    assert torch.backends.cudnn.allow_tf32
    encoder = AudioEmbedder(device="cuda")
    kept, vectors, failures = encoder.embed_files(paths, batch_size=8)
    assert kept == list(map(str, paths)) and not failures
    print("first control", anchor, vectors[15] @ controls[anchor])
    check = np.stack([controls[n] for n in anchors])
    print("additional controls min cosine", (check*vectors[16:]).sum(axis=1).min())
    np.testing.assert_allclose(vectors[16:], check, atol=2e-5, rtol=0)
    x = np.empty((len(names), vectors.shape[1]), dtype=np.float32)
    x[labels] = vectors[:15]
    x[~labels] = np.stack([controls[name] for name in names[~labels]])
    compute = scorer("RelativeDiff", torch.device("cuda"))
    personal, background = compute(x, return_errors=True)
    revised = background-personal
    for method, scores in (("original", original), ("aligned personal", -personal),
                           ("aligned background", background), ("aligned relative", revised)):
        order = np.lexsort((names,-scores))
        print(method, roc_auc_score(labels,scores), [int(labels[order[:k]].sum()) for k in (10,50,100)],
              np.median((np.argsort(order)+1)[labels]), names[order[:50]][labels[order[:50]]].tolist())
    print("paired AUC difference", *compare_auc(labels,revised,original))
    x[names == anchor] = vectors[15]
    corrected = compute(x)
    print("with first control reencoded", roc_auc_score(labels,corrected),
          "hits", [int(labels[np.lexsort((names,-corrected))[:k]].sum()) for k in (10,50,100)])


if __name__ == "__main__":
    main()
