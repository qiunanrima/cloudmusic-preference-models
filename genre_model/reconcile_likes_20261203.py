"""Reconcile a private retry snapshot against locally verified audio IDs.

All private records and named output stay under ncm-playback-dl/tmp. Standard
output contains aggregate counts only.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

from check_local_id_evidence import db_evidence, log_evidence, tag_evidence
from endpoint_bridge import prepare
from id_concordance import resolve


DEFAULT_SINCE = "2026-12-02T00:00:00+08:00"
REFERENCE_SNAPSHOT = "signals_20261129.json"
REFERENCE_IDS = "liked_ids_20261129.txt"
EVIDENCE_LOGS = ("fetch-missing.log.json", "fetch_20261129.json")


class _PrivateArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.exit(2, "error: invalid reconciliation arguments\n")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_object)


def parse_aware_time(value: object) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError("invalid timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError("invalid timestamp") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp must include a timezone")
    return parsed.astimezone(timezone.utc)


def verify_reference_identity(reference: object, liked_ids: list[str]) -> tuple[str, str]:
    """Find the unique playlist in a reference snapshot matching the frozen ID list."""
    if not isinstance(reference, dict) or not isinstance(reference.get("uid"), str):
        raise ValueError("invalid reference identity")
    uid = reference["uid"]
    if not uid:
        raise ValueError("invalid reference identity")
    songs = reference.get("songs")
    playlists = reference.get("playlists")
    if (not isinstance(songs, list) or not isinstance(playlists, list)
            or type(reference.get("songCount")) is not int
            or reference["songCount"] != len(songs)):
        raise ValueError("incomplete reference snapshot")

    if not liked_ids or len(liked_ids) != len(set(liked_ids)):
        raise ValueError("invalid reference ID list")
    known_ids: set[str] = set()
    memberships_by_id: dict[str, object] = {}
    for song in songs:
        if not isinstance(song, dict):
            raise ValueError("invalid reference song row")
        song_id = song.get("id")
        memberships = song.get("playlists")
        if (not isinstance(song_id, str) or not song_id or song_id in known_ids
                or (memberships is not None and not isinstance(memberships, dict))):
            raise ValueError("invalid reference song identity")
        known_ids.add(song_id)
        memberships_by_id[song_id] = memberships

    matches: list[str] = []
    seen_playlist_ids: set[str] = set()
    for playlist in playlists:
        if not isinstance(playlist, dict):
            continue
        playlist_id = playlist.get("id")
        if not isinstance(playlist_id, str) or not playlist_id or playlist_id in seen_playlist_ids:
            continue
        seen_playlist_ids.add(playlist_id)
        counts = (playlist.get("tracks"), playlist.get("trackCount"))
        if (not all(type(count) is int for count in counts)
                or counts[0] != counts[1] or counts[0] != len(liked_ids)):
            continue
        member_ids = {
            song_id for song_id, memberships in memberships_by_id.items()
            if isinstance(memberships, dict) and playlist_id in memberships
        }
        if member_ids == set(liked_ids):
            matches.append(playlist_id)

    if len(matches) != 1:
        raise ValueError("reference playlist identity is not unique")
    return uid, matches[0]


def verify_received_time(snapshot: object, file_mtime: float) -> tuple[datetime, str]:
    """Verify generation precedes a declared receipt time or local file mtime."""
    if not isinstance(snapshot, dict):
        raise ValueError("invalid snapshot")
    generated = parse_aware_time(snapshot.get("generatedAt"))
    if "receivedAt" in snapshot and snapshot["receivedAt"] is not None:
        received = parse_aware_time(snapshot["receivedAt"])
        source = "snapshot_receivedAt"
    else:
        received = datetime.fromtimestamp(file_mtime, tz=timezone.utc)
        source = "local_file_mtime"
    if received < generated:
        raise ValueError("receipt precedes snapshot generation")
    return received, source


def collect_stable_mapping(
    audio_root: Path,
    tmp: Path,
    dbdir: Path | None,
) -> tuple[dict[str, str], dict[str, int], dict[str, int]]:
    """Reuse the repository's ID3, download-log, and optional client-DB evidence."""
    evidence: list[tuple[str, str, str]] = []
    audio_counts: dict[str, int] = {}
    if dbdir is not None:
        evidence.extend(db_evidence(audio_root, dbdir))
        audio_counts["database_evidence"] = len(evidence)

    try:
        tags, tag_counts = tag_evidence(audio_root)
    except ModuleNotFoundError as exc:
        if exc.name != "mutagen":
            raise
        tags, tag_counts = [], {"unavailable": 1}
    evidence.extend(tags)
    audio_counts.update({f"tag_{key}": int(value) for key, value in tag_counts.items()})
    audio_counts["tag_evidence"] = len(tags)

    logged_paths: dict[str, set[str]] = defaultdict(set)
    for filename in EVIDENCE_LOGS:
        path = tmp / filename
        if not path.is_file():
            continue
        records = log_evidence(path)
        fetch = read_json(path)
        items = fetch.get("items") if isinstance(fetch, dict) else None
        local_log_pairs: set[tuple[str, str]] = set()
        if isinstance(items, dict):
            for key, row in items.items():
                if (isinstance(row, dict) and row.get("ok") is True
                        and str(row.get("id")) == key and isinstance(row.get("path"), str)):
                    logged_path = Path(row["path"])
                    logged_paths[logged_path.name.casefold()].add(key)
                    if (logged_path.is_absolute()
                            and logged_path.parent.resolve() == audio_root.resolve()):
                        local_log_pairs.add((key, logged_path.name))
        local_records = [record for record in records if record[:2] in local_log_pairs]
        evidence.extend(local_records)
        audio_counts[f"{filename}_verified"] = len(local_records)

    reused_names = {name for name, ids in logged_paths.items() if len(ids) > 1}
    evidence = [
        (song_id, name, source)
        for song_id, name, source in evidence
        if name.casefold() not in reused_names
        and (name.casefold() not in logged_paths or song_id in logged_paths[name.casefold()])
    ]
    mapping, conflicts = resolve(evidence)

    # Evidence rows establish identity, while this final check establishes that
    # the named local audio file is still present at the documented flat root.
    present = {
        song_id: basename for song_id, basename in mapping.items()
        if (audio_root / basename).is_file()
    }
    audio_counts["reused_log_basenames_excluded"] = len(reused_names)
    audio_counts["stable_mapping_candidates"] = len(mapping)
    audio_counts["local_audio_present"] = len(present)
    return present, audio_counts, conflicts


def _iso_from_epoch_ms(value: int) -> str:
    return datetime.fromtimestamp(value / 1000, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def reconcile_snapshot(
    snapshot: object,
    expected_uid: str,
    playlist_id: str,
    stable_mapping: dict[str, str],
    since: datetime,
    received_at: datetime,
    received_at_source: str,
    identity_conflicts: dict[str, int],
) -> tuple[dict[str, Any], dict[str, int]]:
    """Validate via endpoint_bridge and build private lists plus a safe summary."""
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("songs"), list):
        raise ValueError("invalid snapshot")

    fetch_items = {
        song_id: {"id": song_id, "ok": True, "path": basename}
        for song_id, basename in stable_mapping.items()
    }
    _names, _times, _captured, bridge_counts = prepare(
        snapshot, {"items": fetch_items}, expected_uid, playlist_id,
    )
    since_ms = int(since.timestamp() * 1000)

    additions: list[dict[str, Any]] = []
    unknown: list[dict[str, Any]] = []
    audio_present: list[dict[str, Any]] = []
    unknown_time_count = 0
    playlist_rows = {
        song["id"]: song["playlists"][playlist_id]
        for song in snapshot["songs"]
        if isinstance(song.get("playlists"), dict) and playlist_id in song["playlists"]
    }

    for song_id in sorted(playlist_rows):
        timestamp = playlist_rows[song_id]
        basename = stable_mapping.get(song_id)
        if timestamp is None:
            unknown_time_count += 1
            unknown.append({
                "id": song_id,
                "name": basename,
                "added_at": None,
                "reason": "addition_time_unknown",
                "audio_status": "present" if basename is not None else "unknown",
            })
            continue
        if timestamp < since_ms:
            continue

        entry = {
            "id": song_id,
            "name": basename,
            "added_at": _iso_from_epoch_ms(timestamp),
            "audio_status": "present" if basename is not None else "unknown",
        }
        additions.append(entry)
        if basename is not None:
            audio_present.append(dict(entry))
        else:
            unknown.append({**entry, "reason": "no_conflict_free_local_id_evidence"})

    # Absence of an ID/audio match is not proof that a download is missing.
    confirmed_missing: list[dict[str, Any]] = []
    counts = {
        "snapshot_song_rows": len(snapshot["songs"]),
        "playlist_tracks": bridge_counts["target"],
        "known_additions_since_cutoff": len(additions),
        "unknown_addition_time": unknown_time_count,
        "audio_present_additions": len(audio_present),
        "unknown_additions": len(additions) - len(audio_present),
        "confirmed_missing_additions": len(confirmed_missing),
        "local_audio_present_in_playlist": bridge_counts["matched"],
        "unverified_local_audio_in_playlist": bridge_counts["unresolved"],
        "stable_id_conflicts": int(identity_conflicts.get("excluded_edges", 0)),
        "snapshot_complete": 1,
        "account_playlist_identity_verified": 1,
        "received_time_verified": 1,
    }
    document = {
        "schema_version": 1,
        "identity_verified": True,
        "snapshot_complete": True,
        "received_at_verified": True,
        "received_at_source": received_at_source,
        "received_at": received_at.isoformat().replace("+00:00", "Z"),
        "snapshot_generated_at": parse_aware_time(snapshot["generatedAt"]).isoformat().replace("+00:00", "Z"),
        "since_inclusive": since.isoformat(),
        "counts": counts,
        "additions": additions,
        "confirmed_missing": confirmed_missing,
        "unknown": unknown,
        "audio_present": audio_present,
    }
    return document, counts


def _write_private_output(path: Path, tmp: Path, document: dict[str, Any]) -> None:
    if path.resolve().parent != tmp.resolve():
        raise ValueError("private output must be directly inside the private tmp directory")
    if path.exists():
        raise FileExistsError("private output already exists")
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=tmp,
            prefix=".reconciliation-", suffix=".tmp", delete=False,
        ) as stream:
            temporary = stream.name
            json.dump(document, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Linking the complete file publishes it atomically and refuses an
        # existing destination, including one created after the initial check.
        os.link(temporary, path)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def run(args: argparse.Namespace) -> dict[str, int]:
    tmp = args.private_tmp.resolve()
    audio_root = args.audio_root.resolve()
    snapshot_path = tmp / "signals_20261203_retry.json"
    reference_path = tmp / REFERENCE_SNAPSHOT
    ids_path = tmp / REFERENCE_IDS
    if not all(path.is_file() for path in (snapshot_path, reference_path, ids_path)):
        raise ValueError("required private input is unavailable")

    reference = read_json(reference_path)
    liked_ids = ids_path.read_text(encoding="utf-8-sig").split()
    expected_uid, playlist_id = verify_reference_identity(reference, liked_ids)

    snapshot = read_json(snapshot_path)
    received_at, received_source = verify_received_time(snapshot, snapshot_path.stat().st_mtime)
    since = parse_aware_time(args.since)
    stable_mapping, _evidence_counts, conflicts = collect_stable_mapping(
        audio_root, tmp, args.dbdir.resolve() if args.dbdir else None,
    )
    document, counts = reconcile_snapshot(
        snapshot, expected_uid, playlist_id, stable_mapping, since,
        received_at, received_source, conflicts,
    )
    _write_private_output(args.output.resolve(), tmp, document)
    return counts


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[3]
    tmp = root / "ncm-playback-dl" / "tmp"
    parser = _PrivateArgumentParser(description=__doc__)
    parser.add_argument("--private-tmp", type=Path, default=tmp)
    parser.add_argument("--audio-root", type=Path, default=root)
    parser.add_argument("--dbdir", type=Path, help="Optional local client database directory")
    parser.add_argument("--output", type=Path, default=tmp / "likes_20261203_reconciliation.json")
    parser.add_argument("--since", default=DEFAULT_SINCE)
    args = parser.parse_args(argv)
    try:
        counts = run(args)
    except Exception:
        print("error: reconciliation failed; private inputs were not emitted", file=sys.stderr)
        return 2
    print(json.dumps(counts, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
