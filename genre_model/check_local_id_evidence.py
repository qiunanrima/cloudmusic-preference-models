"""Read-only coverage audit of exact local-ID evidence. Prints counts only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sqlite3

from id_concordance import resolve


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def db_evidence(root, dbdir):
    offline = set()
    with sqlite3.connect((dbdir/"webdb.dat").as_uri()+"?mode=ro", uri=True) as db:
        for (value,) in db.execute("SELECT jsonStr FROM offlineTrack"):
            row = json.loads(value)
            name = row.get("newRelativePath")
            sid = str(row.get("trackId"))
            if (row.get("state") == 4 and sid.isdecimal() and int(sid)>0 and
                    sid == str((row.get("detail") or {}).get("id")) and
                    isinstance(name, str) and Path(name).name == name):
                offline.add((sid, name))
    result = []
    offline_names = Counter(name.casefold() for _, name in offline)
    with sqlite3.connect((dbdir/"library.dat").as_uri()+"?mode=ro", uri=True) as db:
        for filename, tid, size, timestamp in db.execute("SELECT file,tid,filesize,timestamp FROM track"):
            path, sid = Path(filename), str(tid)
            if (path.parent != root or (sid, path.name) not in offline or
                    offline_names[path.name.casefold()] != 1 or not path.is_file()):
                continue
            stat = path.stat()
            if stat.st_size == size and abs(stat.st_mtime - timestamp) <= 1:
                result.append((sid, path.name, "two_client_indexes"))
    return result


def tag_evidence(root):
    from mutagen.id3 import ID3, ID3NoHeaderError
    allowed = {"netease music id", "netease_music_id", "netease song id", "netease_song_id",
               "netease track id", "netease_track_id", "网易云音乐id", "网易云歌曲id"}
    evidence, counts = [], Counter()
    for path in root.glob("*.mp3"):
        counts["files"] += 1
        try:
            tags = ID3(path)
        except ID3NoHeaderError:
            counts["no_id3"] += 1
            continue
        except (OSError, ValueError):
            counts["unreadable"] += 1
            continue
        for tag in tags.values():
            sid = None
            if tag.FrameID == "TXXX" and tag.desc.strip().casefold() in allowed and len(tag.text)==1:
                sid = tag.text[0]
            if tag.FrameID == "WOAS":
                matched = re.fullmatch(r"https?://music\.163\.com/(?:#/)?song\?id=(\d+)", tag.url)
                if matched:
                    sid = matched[1]
            if isinstance(sid, str) and sid.isascii() and sid.isdecimal() and int(sid)>0:
                evidence.append((sid,path.name,"explicit_tag"))
    return evidence, counts


def log_evidence(path):
    records = []
    for key, row in load(path)["items"].items():
        if row.get("ok") is not True or str(row.get("id")) != key:
            continue
        file = Path(row["path"])
        if not file.is_absolute() or not file.is_file():
            continue
        stat = file.stat()
        if stat.st_size == row["bytes"] and abs(stat.st_mtime-row["at"])<=2:
            records.append((key,file.name,"download"))
    return records


def audited_mapping(root, dbdir, playlist_id):
    temp = root/"ncm-playback-dl/tmp"
    snapshot = load(temp/"signals_20261129.json")
    target = {row["id"] for row in snapshot["songs"] if playlist_id in row["playlists"]}
    assert target == set((temp/"liked_ids_20261129.txt").read_text(encoding="utf-8-sig").split())
    frozen = load(root/"genre_model/outputs/prospective_outside_20261130.json")
    baseline, candidates = set(frozen["baseline"]), {row[0] for row in frozen["songs"]}
    evidence = db_evidence(root,dbdir)
    tags, counts = tag_evidence(root)
    print("tags",dict(counts),"explicit associations",len(tags),"database associations",len(evidence))
    evidence.extend(tags)
    logged_paths = {}
    for name in ("fetch-missing.log.json","fetch_20261129.json"):
        records = log_evidence(temp/name)
        print(name,"eligible",len(records))
        evidence.extend(records)
        for key, row in load(temp/name)["items"].items():
            if row.get("ok") is True and str(row.get("id")) == key and row.get("path"):
                logged_paths.setdefault(Path(row["path"]).name.casefold(),set()).add(key)
    reused = {name for name,ids in logged_paths.items() if len(ids)>1}
    evidence = [(sid,name,source) for sid,name,source in evidence if name.casefold() not in reused
                and (name.casefold() not in logged_paths or sid in logged_paths[name.casefold()])]
    print("reused log names",len(reused))
    mapping, conflicts = resolve(evidence)
    prior={str(k) for k,r in load(temp/"fetch_20261129.json")["items"].items()
           if r.get("ok") is True and str(r.get("id"))==k and r.get("path")} & target
    mapped = target & mapping.keys()
    print("conflicts",conflicts)
    print("all stable IDs",len(mapping),"target",len(target),"mapped",len(mapped),"missing",len(target-mapped))
    print("historical-only mapping / newly covered / prior retained",len(prior-mapped),len(mapped-prior),len(prior&mapped))
    for key,names in (("baseline",baseline),("candidates",candidates)):
        print(key,"any stable ID",len(names & set(mapping.values())),"target ID",sum(mapping[i] in names for i in mapped))
    return mapping, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("dbdir",type=Path)
    parser.add_argument("playlist_id")
    args = parser.parse_args()
    audited_mapping(args.root.resolve(),args.dbdir.resolve(),args.playlist_id)


if __name__ == "__main__":
    main()
