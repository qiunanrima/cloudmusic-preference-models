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
    parser.add_argument("--antithetic", action="store_true",
                        help="Select the single highest-scored excerpt using paired positive/negative noise")
    args = parser.parse_args()
    encoder = AudioEmbedder()
    compute = scorer("RelativeDiff", torch.device(encoder.device))
    for path in args.audio:
        vectors, starts, frames = encoder.embed_file(path, blocks=15, return_offsets=True)
        scores = compute(vectors, antithetic=args.antithetic)
        best, second = np.argsort(-scores, kind="stable")[:2]
        gap = scores[best]-scores[second]
        print(path.name, "duration seconds", round(frames/44100,3), "score gap", round(gap,6))
        if frames < 7*44100:
            print("whole short recording (encoder repeats audio)", 0., frames/44100)
            continue
        # The two-window margin was calibrated only for independent noise.
        keep_second = not args.antithetic and gap <= 0.005161606706678867
        for i in ([best, second] if keep_second else [best]):
            assert 0 <= starts[i] <= frames-7*44100
            print("window", i+1, "seconds", round(starts[i]/44100,3), round(starts[i]/44100+7,3),
                  "score", round(scores[i],6))


if __name__ == "__main__":
    main()
