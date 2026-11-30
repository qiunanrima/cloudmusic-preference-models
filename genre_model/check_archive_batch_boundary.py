"""Replay selected manifest positions around the logged October batch-size change."""
from pathlib import Path

import numpy as np
import torch

from export_128k_comparison import OUT, readrows
from msclap_audio import AudioEmbedder, default_vector_cache, read_vectors, unit_rows


def main():
    paths, archived = read_vectors(default_vector_cache())
    indices = [1, 158, 159, 160, 161, len(paths)-1]
    assert "DEAD WRONG FUNK" in Path(paths[1]).name
    log = (OUT / "vectorization_128k.log").read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(log[:-1]):
        if line.startswith("source="):
            print(line.split("cached=")[-1], log[i+1])
    cases = {r["file"] for r in readrows(OUT / "outside_likes_full_20261130.csv") if r["new_like"] == "False"}
    print("background controls in first 160", sum(Path(p).name in cases for p in paths[:160]))
    encoder = AudioEmbedder(device="cuda")
    assert torch.backends.cudnn.allow_tf32
    for idx in indices:
        captured = []
        hook = encoder.model.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach()))
        try:
            encoder.embed_file(paths[idx])
        finally:
            hook.remove()
        wave, = captured
        cosines = []
        with torch.inference_mode():
            for size in (1, 4, 5, 8):
                vec = encoder.model(wave.repeat(size, 1))[0][:1]
                cosines.append(float(unit_rows(vec.cpu().numpy())[0] @ archived[idx]))
        print(idx, "cosine for 1/4/5/8", cosines, flush=True)


if __name__ == "__main__":
    main()
