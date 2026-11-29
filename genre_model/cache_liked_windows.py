"""Cache query windows per recording for repeatable pooling experiments."""
from pathlib import Path

import numpy as np

from msclap_audio import AudioEmbedder, PREPROCESS_ID
from preference_knn import ROOT, PreferenceModel


MODEL = ROOT / "models_archive/knn_preference/20261129_liked"
CACHE = Path(__file__).parent / "cache" / "liked_windows_20261129"


def main():
    model = PreferenceModel(MODEL)
    CACHE.mkdir(exist_ok=True)
    encoder = AudioEmbedder()
    for i, row in enumerate(model.rows):
        source = ROOT / row["文件"]
        target = CACHE / (source.name + ".npz")
        stamp = source.stat()
        if target.exists():
            with np.load(target) as stored:
                if (stored["mtime"] == stamp.st_mtime_ns and stored["protocol"] == PREPROCESS_ID
                        and stored["windows"].shape == (15, 1024)):
                    continue
        windows = encoder.embed_file(source, blocks=15)
        temp = target.with_suffix(".tmp.npz")
        np.savez_compressed(temp, windows=windows, mtime=stamp.st_mtime_ns, protocol=PREPROCESS_ID)
        temp.replace(target)
        if (i + 1) % 50 == 0:
            print(i + 1, flush=True)


if __name__ == "__main__":
    main()
