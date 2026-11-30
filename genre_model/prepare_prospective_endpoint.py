"""Audit or export a local playlist snapshot for prospective replay."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from endpoint_bridge import prepare


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("fetch", type=Path)
    parser.add_argument("expected_uid")
    parser.add_argument("expected_playlist")
    parser.add_argument("--export", type=Path, help="Create a new private output directory")
    args = parser.parse_args()
    names, times, captured, counts = prepare(read(args.snapshot), read(args.fetch),
                                             args.expected_uid, args.expected_playlist)
    print(json.dumps(counts))
    print("verified playlist capture time available", captured is not None)
    if args.export is None:
        return
    earliest = int(datetime.fromisoformat("2026-12-31T00:00:00+08:00").timestamp()*1000)
    if captured is None or captured < earliest or counts["unresolved"] or not names:
        raise ValueError("Verified endpoint time and complete ID mapping are required")
    dest = args.export.absolute()
    if dest.exists():
        raise FileExistsError("Output directory already exists")
    with TemporaryDirectory(dir=dest.parent) as scratch:
        staging = Path(scratch) / "endpoint"
        staging.mkdir()
        (staging/"filenames.txt").write_text("\n".join(names)+"\n", encoding="utf-8")
        (staging/"added_times.json").write_text(json.dumps(times, ensure_ascii=False), encoding="utf-8")
        (staging/"snapshot_ms.txt").write_text(str(captured), encoding="ascii")
        staging.rename(dest)


if __name__ == "__main__":
    main()
