"""Encode the exact same center waveform with different batch companions."""
import argparse
from pathlib import Path

import numpy as np
import torch

from cache_liked_windows import CACHE
from msclap_audio import AudioEmbedder, default_vector_cache, read_vectors, unit_rows


def trace_stages(encoder, wave):
    stages = {}
    handles = []
    def monitor(name):
        def capture(module, args, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if torch.is_tensor(tensor):
                stages[name] = tensor[0].detach().float().cpu().flatten()
        return capture
    for name, module in encoder.model.named_modules():
        name = name.replace("base.htsat.", "base.")
        if name in ("base.spectrogram_extractor.stft.conv_real", "base.spectrogram_extractor.stft.conv_imag",
                    "base.spectrogram_extractor", "base.logmel_extractor", "base.bn0", "base.patch_embed",
                    "base.layers.0", "base.layers.1", "base.layers.2", "base.layers.3", "projection"):
            handles.append(module.register_forward_hook(monitor(name)))
    try:
        with torch.inference_mode():
            encoder.model(wave[None].to(encoder.device))
            solo = stages.copy()
            encoder.model(wave.repeat(8, 1).to(encoder.device))
        for name, one in solo.items():
            batch = stages[name]
            print(name, "relative L2", float(torch.linalg.vector_norm(one-batch)/torch.linalg.vector_norm(one)))
    finally:
        for handle in handles:
            handle.remove()
    front = encoder.model.base.htsat
    with torch.inference_mode():
        x = wave[None].to(encoder.device)
        spectrum = front.spectrogram_extractor(x)
        mel_one = front.logmel_extractor(spectrum)
        mel_eight = front.logmel_extractor(spectrum.repeat(8, 1, 1, 1))[:1]
        print("fixed spectrum logmel relative L2", float((mel_one-mel_eight).norm()/mel_one.norm()))
        original = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32 = False
            a = encoder.model(x)[0][0]
            b = encoder.model(x.repeat(8, 1))[0][0]
            print("cuDNN TF32 initially", original, "disabled final cosine",
                  float(torch.nn.functional.cosine_similarity(a,b,dim=0)))
        finally:
            torch.backends.cudnn.allow_tf32 = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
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
        if args.trace:
            trace_stages(encoder, waves[7])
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
