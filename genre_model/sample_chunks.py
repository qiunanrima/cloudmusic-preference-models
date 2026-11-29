"""Extract one centered WAV excerpt from each equal-duration block of a song."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def sample_chunks(source, output, blocks, seconds):
    with sf.SoundFile(source) as audio:
        frames = len(audio)
        width = round(seconds * audio.samplerate)
        if not frames or width < 1 or blocks < 1:
            raise ValueError("Expected nonempty audio, positive blocks and duration")
        count = min(blocks, max(1, frames // width))
        output.mkdir(parents=True, exist_ok=False)
        for index in range(count):
            left = frames * index // count
            right = frames * (index + 1) // count
            start = left + max(0, (right - left - width) // 2)
            audio.seek(start)
            clip = audio.read(width, dtype="float32", always_2d=True)
            if len(clip) < width:
                clip = np.tile(clip, ((width + len(clip) - 1) // len(clip), 1))[:width]
            name = f"{index + 1:02d}_{start / audio.samplerate:.3f}s.wav"
            sf.write(output / name, clip, audio.samplerate, subtype="FLOAT")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="New directory for excerpts")
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=7)
    args = parser.parse_args()
    sample_chunks(args.source, args.output, args.blocks, args.seconds)
