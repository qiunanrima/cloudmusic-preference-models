"""Pure validation and normalization for public endpoint snapshot data."""

from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import PureWindowsPath


class BridgeError(ValueError):
    """Raised when endpoint data does not match the expected public schema."""


def _require(condition, message):
    if not condition:
        raise BridgeError(message)


def _parse_time(value):
    _require(isinstance(value, str) and bool(value), "invalid timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise BridgeError("invalid timestamp") from None
    _require(parsed.tzinfo is not None and parsed.utcoffset() is not None,
             "timestamp must include a timezone")
    return parsed


def _epoch_ms(value):
    utc_value = value.astimezone(timezone.utc)
    delta = utc_value - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return delta.days * 86_400_000 + delta.seconds * 1_000 + delta.microseconds // 1_000


def prepare(snapshot, fetch, uid, pid):
    """Validate snapshot/fetch data and return basenames plus audit metadata.

    ``snapshot`` contains ``uid``, ``generatedAt``, ``playlists`` and ``songs``.
    A song belongs to a playlist when its ``playlists`` mapping contains that
    playlist ID; the associated value may be null. ``fetch.items`` maps song
    IDs to rows containing ``id``, ``ok`` and ``path``.

    Missing or invalid fetch rows are counted as unresolved. This function does
    not perform I/O or decide whether unresolved rows are acceptable for export.
    """
    _require(isinstance(snapshot, dict), "invalid snapshot")
    _require(isinstance(uid, str) and isinstance(pid, str), "invalid identifiers")
    _require(snapshot.get("uid") == uid, "snapshot uid mismatch")
    _require(not snapshot.get("error"), "snapshot reports an error")

    playlists = snapshot.get("playlists")
    songs = snapshot.get("songs")
    _require(isinstance(playlists, list) and isinstance(songs, list),
             "invalid snapshot collections")
    targets = [row for row in playlists
               if isinstance(row, dict) and row.get("id") == pid]
    _require(len(targets) == 1, "target playlist must be unique")
    playlist = targets[0]

    _require(not playlist.get("error"), "target playlist reports an error")
    counts = (playlist.get("tracks"), playlist.get("trackCount"))
    _require(all(type(value) is int for value in counts), "invalid playlist counts")
    _require(counts[0] == counts[1], "playlist counts do not match")
    _require(snapshot.get("songCount") == len(songs), "snapshot song count mismatch")

    seen_ids = set()
    target_ids = {}
    for song in songs:
        _require(isinstance(song, dict), "invalid song row")
        song_id = song.get("id")
        _require(isinstance(song_id, str) and bool(song_id), "invalid song id")
        _require(song_id not in seen_ids, "duplicate song row")
        seen_ids.add(song_id)

        memberships = song.get("playlists")
        _require(memberships is None or isinstance(memberships, Mapping),
                 "invalid song playlists")
        if memberships is not None and pid in memberships:
            target_ids[song_id] = memberships[pid]

    _require(len(target_ids) == counts[0], "target playlist count does not match songs")

    generated_at = _parse_time(snapshot.get("generatedAt"))
    captured_raw = playlist.get("capturedAt")
    capture_missing = "capturedAt" not in playlist or captured_raw is None
    captured_at = None if capture_missing else _parse_time(captured_raw)
    _require(captured_at is None or captured_at <= generated_at,
             "capture time is after generation time")
    upper_ms = _epoch_ms(captured_at or generated_at)
    for timestamp in target_ids.values():
        _require(timestamp is None or (type(timestamp) is int and
                 10**12 <= timestamp <= upper_ms), "invalid playlist addition time")

    _require(isinstance(fetch, dict), "invalid fetch result")
    items = fetch.get("items")
    _require(isinstance(items, Mapping), "invalid fetch items")

    names = []
    times = {}
    matched_ids = set()
    seen_names = set()
    for song_id in target_ids:
        row = items.get(song_id)
        if not isinstance(row, dict) or row.get("id") != song_id or row.get("ok") is not True:
            continue
        path = row.get("path")
        if not isinstance(path, str) or not path.strip():
            continue
        name = PureWindowsPath(path).name
        if not name or name in {".", ".."} or any(c in name for c in "\r\n") or name != name.strip():
            continue
        collision_key = name.casefold()
        _require(collision_key not in seen_names, "matched basenames collide")
        seen_names.add(collision_key)
        matched_ids.add(song_id)
        names.append(name)
        times[name] = target_ids[song_id]

    return sorted(names), times, None if captured_at is None else _epoch_ms(captured_at), {
            "target": len(target_ids),
            "matched": len(matched_ids),
            "unresolved": len(target_ids) - len(matched_ids),
            "unknown_addition_time": sum(t is None for t in target_ids.values()),
    }
