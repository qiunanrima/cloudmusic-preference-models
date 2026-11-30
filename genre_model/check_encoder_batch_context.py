"""Encode the exact same center waveform with different batch companions."""
from pathlib import Path

import numpy as np
import torch

from cache_liked_windows import CACHE
from msclap_audio import AudioEmbedder, default_vector_cache, read_vectors, unit_rows


def main():
    paths, bank = read_vectors(default_vector_cache())
    with np.load(Path(__file__).parent / "outputs/four_song_vectors_128k.npz") as queries:
        query_names = {Path(p).name for p in queries["paths"]}
    sources = [(Path(p), bank[i]) for i, p in enumerate(paths) if Path(p).name in query_names
               and Path(p).is_file() and (CACHE / (Path(p).name + ".npz")).exists()]
    assert sources
    encoder = AudioEmbedder()
    for path, archived in sources:
        batches = []
        def capture(module, args):
            batches.append(args[0].detach().cpu().clone())
        handle = encoder.model.register_forward_pre_hook(capture)
        try:
            fresh = encoder.embed_file(path, blocks=15)
        finally:
            handle.remove()
        waves = torch.cat(batches)
        assert waves.shape == (15, 7*44100)
        with np.load(CACHE / (path.name + ".npz")) as stored:
            cache = stored["windows"][7]
        print(path.name, "old vs stored", archived @ cache, "fresh vs stored", fresh[7] @ cache)
        for mode, indices in (("alone", [7]), ("original pair", [6,7]), ("other pair", [0,7]),
                              ("eight mixed", list(range(8))), ("eight identical", [7]*8)):
            with torch.inference_mode():
                out, _ = encoder.model(waves[indices].to(encoder.device))
            center = unit_rows(out.cpu().numpy())[-1]
            if mode == "alone":
                solo = center
            print(mode, "cosine to alone/fresh/old", *(float(center @ ref) for ref in (solo, fresh[7], archived)))
            if mode == "original pair":
                np.testing.assert_allclose(center, fresh[7], atol=1e-6, rtol=0)


if __name__ == "__main__":
    main()
