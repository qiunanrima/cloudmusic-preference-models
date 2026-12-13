"""Local, aggregate-only interim coverage audit; never print private records."""
from __future__ import annotations

import argparse
import contextlib
from datetime import timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import sys

from endpoint_bridge import prepare
from reconcile_likes_20261203 import (
    collect_stable_mapping, parse_aware_time, read_json,
    verify_received_time, verify_reference_identity,
)

FREEZE_SHA256 = "b1f854e5bd42c75c52f3e2bed84ea1f83d7659c5b0c45d19312168d884dc392d"
FREEZE_MS = int(parse_aware_time("2026-11-30T19:48:03+08:00").timestamp() * 1000)
LOCAL_TZ = timezone(timedelta(hours=8))


def require(condition):
    if not condition:
        raise ValueError("coverage validation failed")


def load_freeze(path, expected=FREEZE_SHA256):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected)
    data = read_json(path)
    require(data["methods"] == ["four_center", "single_center", "ar_weighted"])
    baseline, rows = data["baseline"], data["songs"]
    require(len(baseline) == 1435 and len(rows) == 1831)
    names = []
    for row in rows:
        require(isinstance(row, list) and len(row) == 4)
        require(all(type(v) in (int, float) and math.isfinite(v) for v in row[1:]))
        names.append(row[0])
    for collection in (baseline, names):
        require(all(isinstance(n, str) and n and Path(n).name == n for n in collection))
        require(len(set(collection)) == len(collection))
    require(set(baseline).isdisjoint(names))
    return set(baseline), set(names)


def validated_snapshot(document, uid, pid, expected_day, mtime):
    # Existing bridge rejects duplicate IDs, wrong account/playlist, incomplete
    # membership and future or malformed membership timestamps.
    prepare(document, {"items": {}}, uid, pid)
    require(type(document.get("songCount")) is int)
    generated = parse_aware_time(document["generatedAt"])
    require(generated.astimezone(LOCAL_TZ).date().isoformat() == expected_day)
    receipt, source = verify_received_time(document, mtime)
    target = [p for p in document["playlists"] if p.get("id") == pid][0]
    captured = target.get("capturedAt")
    upper = parse_aware_time(captured) if captured is not None else generated
    members = {s["id"]: s["playlists"][pid] for s in document["songs"]
               if pid in (s.get("playlists") or {})}
    return members, upper, generated, receipt, source, captured is not None


def compare(old, new, uid, pid, mapping, baseline, candidates, mtimes):
    a, a_time, a_gen, a_receipt, a_source, a_capture = validated_snapshot(
        old, uid, pid, "2026-12-03", mtimes[0])
    b, b_time, b_gen, b_receipt, b_source, b_capture = validated_snapshot(
        new, uid, pid, "2026-12-14", mtimes[1])
    require(a_gen < b_gen and a_time < b_time and a_receipt <= b_receipt)
    require(len(a) == 1497 and len(b) == 1500)
    added, removed, retained = b.keys() - a.keys(), a.keys() - b.keys(), a.keys() & b.keys()
    require(len(added) == 4 and len(removed) == 1)
    changed = sum(a[k] != b[k] for k in retained)
    require(changed == 0)
    lower_ms, upper_ms = int(a_time.timestamp() * 1000), int(b_time.timestamp() * 1000)
    result = {
        "earlier_playlist_tracks": len(a), "later_playlist_tracks": len(b),
        "added_ids": len(added), "removed_ids": len(removed), "retained_ids": len(retained),
        "retained_changed_membership_time": changed,
        "same_account_and_reference_playlist_verified": True,
        "complete_unique_id_sets_verified": True,
        "ordered_generation_capture_receipt_verified": True,
        "explicit_capture_times": int(a_capture) + int(b_capture),
        "receipt_from_local_mtime": sum(s == "local_file_mtime" for s in (a_source, b_source)),
        "added_time_unknown": 0, "added_time_before_or_at_earlier_snapshot": 0,
        "added_time_after_freeze_and_within_interval": 0,
        "verified_same_version_audio": 0, "unverified_same_version_audio": 0,
        "verified_frozen_candidate_intersection": 0,
        "verified_frozen_baseline_intersection": 0,
        "verified_outside_frozen_candidates_and_baseline": 0,
        "eligible_frozen_candidate_intersection": 0,
    }
    for sid in added:
        stamp = b[sid]
        eligible = False
        if stamp is None:
            result["added_time_unknown"] += 1
        elif stamp <= lower_ms:
            result["added_time_before_or_at_earlier_snapshot"] += 1
        else:
            require(FREEZE_MS < stamp <= upper_ms)
            result["added_time_after_freeze_and_within_interval"] += 1
            eligible = True
        name = mapping.get(sid)
        if name is None:
            result["unverified_same_version_audio"] += 1
            continue
        result["verified_same_version_audio"] += 1
        if name in candidates:
            result["verified_frozen_candidate_intersection"] += 1
            result["eligible_frozen_candidate_intersection"] += int(eligible)
        elif name in baseline:
            result["verified_frozen_baseline_intersection"] += 1
        else:
            result["verified_outside_frozen_candidates_and_baseline"] += 1
    result["frozen_candidates"] = len(candidates)
    result["frozen_baseline_files"] = len(baseline)
    result["formal_prospective_endpoint"] = False
    return result


def run(root, dbdir=None):
    tmp = root / "ncm-playback-dl/tmp"
    reference = read_json(tmp / "signals_20261129.json")
    uid, pid = verify_reference_identity(
        reference, (tmp / "liked_ids_20261129.txt").read_text(encoding="utf-8-sig").split())
    prepare(reference, {"items": {}}, uid, pid)
    baseline, candidates = load_freeze(root / "genre_model/outputs/prospective_outside_20261130.json")
    paths = [tmp / "signals_20261203_retry.json", tmp / "signals_20261214.private.json"]
    documents = [read_json(p) for p in paths]
    mapping, evidence, conflicts = collect_stable_mapping(root, tmp, dbdir)
    result = compare(*documents, uid, pid, mapping, baseline, candidates,
                     [p.stat().st_mtime for p in paths])
    result["stable_local_id_mapping"] = len(mapping)
    result["excluded_conflicting_id_filename_edges"] = conflicts["excluded_edges"]
    result["evidence_aggregate"] = evidence
    return result


class PrivateParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "error: invalid coverage audit arguments\n")


def main(argv=None):
    parser = PrivateParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("F:/CloudMusic"))
    parser.add_argument("--dbdir", type=Path)
    args = parser.parse_args(argv)
    try:
        # Suppress incidental library diagnostics as well as private exceptions.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = run(args.root.resolve(), args.dbdir.resolve() if args.dbdir else None)
    except Exception:
        print("error: local coverage audit failed; private details suppressed", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=True, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
