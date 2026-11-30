"""Print timestamps for one or two candidate excerpts in a local recording."""
import argparse
from pathlib import Path

import numpy as np
import torch

from benchmark_window_rerank import scorer
from msclap_audio import AudioEmbedder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, nargs="+")
    paths = parser.parse_args().audio
    encoder = AudioEmbedder()
    compute = scorer("RelativeDiff", torch.device(encoder.device))
    for path in paths:
        vectors, starts, frames = encoder.embed_file(path, blocks=15, return_offsets=True)
        scores = compute(vectors)
        best, second = np.argsort(-scores, kind="stable")[:2]
        gap = scores[best]-scores[second]
        print(path.name, "duration seconds", round(frames/44100,3), "score gap", round(gap,6))
        if frames < 7*44100:
            print("whole short recording (encoder repeats audio)", 0., frames/44100)
            continue
        for i in ([best, second] if gap <= 0.005161606706678867 else [best]):
            assert 0 <= starts[i] <= frames-7*44100
            print("window", i+1, "seconds", round(starts[i]/44100,3), round(starts[i]/44100+7,3),
                  "score", round(scores[i],6))


if __name__ == "__main__":
    main()
