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
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--antithetic", action="store_true",
                        help="Select the single highest-scored excerpt using paired positive/negative noise")
    sampling.add_argument("--paired-shortlist", action="store_true",
                          help="Use paired noise and retain a second excerpt when the scores are close")
    sampling.add_argument("--staged-shortlist", action="store_true",
                          help="Refine the three highest coarse scores using four additional noise samples")
    args = parser.parse_args()
    encoder = AudioEmbedder()
    compute = scorer("RelativeDiff", torch.device(encoder.device))
    for path in args.audio:
        vectors, starts, frames = encoder.embed_file(path, blocks=15, return_offsets=True)
        if args.staged_shortlist:
            coarse = compute(vectors, repeats=4, antithetic=True)
            candidates = np.sort(np.argsort(-coarse, kind="stable")[:3])
            continued = compute(vectors[candidates], repeats=4, repeat_offset=4, antithetic=True)
            scores = (coarse[candidates] + continued) / 2
            positions = candidates
        else:
            scores = compute(vectors, antithetic=args.antithetic or args.paired_shortlist)
            positions = np.arange(len(scores))
        best, second = np.argsort(-scores, kind="stable")[:2]
        gap = scores[best]-scores[second]
        print(path.name, "duration seconds", round(frames/44100,3), "score gap", round(gap,6))
        if frames < 7*44100:
            print("whole short recording (encoder repeats audio)", 0., frames/44100)
            continue
        paired_list = args.paired_shortlist or args.staged_shortlist
        threshold = 0.0007454585283994675 if paired_list else 0.005161606706678867
        keep_second = not args.antithetic and gap <= threshold
        for i in ([best, second] if keep_second else [best]):
            position = positions[i]
            assert 0 <= starts[position] <= frames-7*44100
            print("window", position+1, "seconds", round(starts[position]/44100,3), round(starts[position]/44100+7,3),
                  "score", round(scores[i],6))


if __name__ == "__main__":
    main()
