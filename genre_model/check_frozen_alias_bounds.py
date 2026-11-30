"""Anonymous baseline-identity annotation for two frozen paired comparisons."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from alias_bounds import summarize
from check_local_id_evidence import audited_mapping
from prospective_audio_phase import CUTOFF
from prospective_outside import OUT, ROOT, evaluate


NOTE = OUT / "frozen_candidate_identity_20261201.json"
PAIRS = (
    ("prospective_knn_20261201.json","581db3f1f74c2acab9574da57568442cb242045984f8a96283c730b4a5bc9875",
     "four_center","october_knn"),
    ("prospective_phase_20261201.json","4e56a65d5114cb347d90f6dc4fcc8335649a6fdf924bd8831294f1b73908ffa1",
     "audio_phase_three","fixed_three"),
)


def checked(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Archive digest mismatch")
    return json.loads(raw)


def report(annotations, endpoint=None):
    prior, other = map(set, (annotations["prior"], annotations["other"]))
    for filename, digest, first, second in PAIRS:
        path = OUT/filename
        lock = checked(path,digest)
        assert (prior|other) <= {r[0] for r in lock["songs"]}
        groups = []
        for method in (first,second):
            column = lock["methods"].index(method)+1
            groups.append({r[0] for r in sorted(lock["songs"], key=lambda r:(-r[column],r[0]))[:50]})
        hits = None
        if endpoint:
            snap, times, end = endpoint
            if end < int(datetime.fromisoformat("2026-12-31T00:00:00+08:00").timestamp()*1000):
                raise ValueError("Snapshot precedes planned endpoint")
            actual = evaluate(snap,digest,times,end,lock=path,cutoff=CUTOFF)
            hits = actual[first] | actual[second]
        print(first,second,json.dumps(summarize(*groups,prior,other,hits),sort_keys=True))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="op",required=True)
    freeze=sub.add_parser("freeze")
    freeze.add_argument("dbdir",type=Path)
    freeze.add_argument("playlist_id")
    replay=sub.add_parser("evaluate")
    replay.add_argument("annotation_sha256")
    replay.add_argument("snapshot",type=Path)
    replay.add_argument("added_times",type=Path)
    replay.add_argument("snapshot_ms",type=int)
    args=parser.parse_args()
    if args.op=="evaluate":
        report(checked(NOTE,args.annotation_sha256),(args.snapshot,args.added_times,args.snapshot_ms))
        return
    mapping,target=audited_mapping(ROOT,args.dbdir.resolve(),args.playlist_id)
    source,digest,*_=PAIRS[0]
    pool={r[0] for r in checked(OUT/source,digest)["songs"]}
    prior=sorted(name for sid,name in mapping.items() if sid in target and name in pool)
    other=sorted(name for sid,name in mapping.items() if sid not in target and name in pool)
    assert len(prior)==len(set(prior))==11 and len(other)==len(set(other))==66
    annotations=dict(prior=prior,other=other)
    payload=json.dumps(annotations,ensure_ascii=False,separators=(",",":")).encode()
    if NOTE.exists():
        assert NOTE.read_bytes()==payload
    else:
        if datetime.now().timestamp()*1000 >= CUTOFF:
            raise ValueError("Pre-observation annotation deadline reached")
        with NOTE.open("xb") as stream:
            stream.write(payload)
    print("annotation SHA256",hashlib.sha256(payload).hexdigest())
    report(annotations)


if __name__=="__main__":
    main()
