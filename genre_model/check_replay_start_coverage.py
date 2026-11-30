"""Inspect fixed ranking groups against two authenticated replay starting snapshots."""
import hashlib
import json
from datetime import datetime
from itertools import combinations

from prospective_replay_counts import LOCK, ROOT
from replay_rank_groups import rank_groups


def verified(path, digest):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError("Replay input digest mismatch")
    return json.loads(raw.decode("utf-8-sig"))


def main():
    tmp=ROOT/"ncm-playback-dl/tmp"
    lock=verified(LOCK,"0824345d7a94b0aab7fa63f865fe64d74ff5ce2b1ee8c4db58c064d9c655bbf9")
    old=verified(tmp/"playcounts_20261129.json","12ecdbfb73a9642b4eae877ad259b0c3bce4008713a9259c054922a62702ce00")
    new=verified(tmp/"replay_counts_20261201.json","2f1b6be09198e3edc8a6e8063136a7ab043b5e91f2423ea5f7a446c1f04ef1d2")
    before,after=(datetime.fromisoformat(d["updatedAt"]) for d in (old,new))
    keys={r[0] for r in lock["rows"]}
    assert len(keys)==360 and set(new["counts"])==keys and before<after
    original,original_timed,supplement,timed=set(),set(),set(),set()
    for sid, start, *_ in lock["rows"]:
        oldrow,newrow=old["counts"][sid],new["counts"][sid]
        assert type(start) is int and 0<=start==oldrow["playCount"]
        original.add(sid)
        if oldrow.get("observedAt"):
            stamp=datetime.fromisoformat(oldrow["observedAt"])
            assert stamp.tzinfo is not None and stamp<=before
            original_timed.add(sid)
        count=newrow["playCount"]
        assert type(count) is int and count>=start
        supplement.add(sid)
        if newrow.get("observedAt"):
            stamp=datetime.fromisoformat(newrow["observedAt"])
            assert stamp.tzinfo is not None and before<stamp<=after
            timed.add(sid)
    def show(label, group):
        print(label,len(group),*(len(group&s) for s in (original,original_timed,supplement,timed)))
    print("group / frozen / original count / original timed / supplement count / supplement timed")
    show("all",keys)
    fields=["id",*lock["methods"]]
    ranks=rank_groups([dict(zip(fields,row,strict=True)) for row in lock["rows"]],
                      lock["methods"],50)["memberships"]
    for method,group in ranks.items():
        show(method,group)
    for a,b in combinations(lock["methods"],2):
        left,right=ranks[a],ranks[b]
        for part,subset in (("shared",left&right),("left",left-right),("right",right-left)):
            show(f"{a}/{b}/{part}",subset)


if __name__=="__main__":
    main()
