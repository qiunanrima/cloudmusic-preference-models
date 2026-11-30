"""Exact tie probabilities for two overlapping frozen lists under uniform additions."""
from collections import Counter
from itertools import combinations
from math import comb

from prospective_audio_phase import DEST, hashlib, json


def counts(n, exclusive, additions):
    ways = Counter()
    for a in range(min(exclusive, additions) + 1):
        for b in range(min(exclusive, additions - a) + 1):
            rest = additions-a-b
            if rest <= n-2*exclusive:
                ways[a-b] += comb(exclusive, a)*comb(exclusive, b)*comb(n-2*exclusive, rest)
    assert sum(ways.values()) == comb(n, additions)
    assert all(ways[k] == ways[-k] for k in ways)
    return ways


def main():
    raw = DEST.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "4e56a65d5114cb347d90f6dc4fcc8335649a6fdf924bd8831294f1b73908ffa1"
    data = json.loads(raw)
    rows = data["songs"]
    def top(method):
        col = data["methods"].index(method)+1
        return {r[0] for r in sorted(rows, key=lambda r: (-r[col], r[0]))[:50]}
    audio, fixed = top("audio_phase_three"), top("fixed_three")
    n, exclusive = len(rows), len(audio-fixed)
    assert len(audio) == len(fixed) == 50
    for k in range(8):
        brute = Counter(sum(i in (0,1) for i in s)-sum(i in (2,3) for i in s)
                        for s in combinations(range(7), k))
        assert counts(7, 2, k) == brute
    print("pool/shared/exclusive each", n, len(audio & fixed), exclusive)
    for k in (5, 15, 30, 60):
        ways = counts(n, exclusive, k)
        total = comb(n, k)
        print(k, "tie / abs gap 1 / abs gap >=2 / neither exclusive hit",
              ways[0]/total, 2*ways[1]/total, (total-ways[0]-2*ways[1])/total,
              comb(n-2*exclusive, k)/total)


if __name__ == "__main__":
    main()
