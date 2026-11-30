"""Measure top-50 discovery after limiting each credited artist to one entry."""
import numpy as np

from audit_outside_artists import credits
from check_discovery_ranks import discovery_scores
from check_interleaved_discovery import interleave


def main():
    names, labels, scores = discovery_scores()
    credited = [credits(name) for name in names]
    four, single, ar = [np.lexsort((names, -s)) for s in scores]
    orders = {"four": four, "single": single, "ar": ar,
              "four+ar": interleave(four, ar), "single+ar": interleave(single, ar)}
    print("candidates / new likes / missing credits", len(names), labels.sum(),
          sum(not c for c in credited))
    for method, order in orders.items():
        before = set(order[:50])
        seen, selected = set(), set()
        for depth, i in enumerate(order, 1):
            if seen.isdisjoint(credited[i]):
                selected.add(i)
                seen.update(credited[i])
                if len(selected) == 50:
                    break
        assert len(selected) == 50 and len(seen) == sum(len(credited[i]) for i in selected)
        hits = lambda items: sum(int(labels[i]) for i in items)
        print(method, "scanned / replaced / credited artists before-after / hits before-after / gained-lost",
              depth, len(selected - before), len(set().union(*(credited[i] for i in before))),
              len(seen), hits(before), hits(selected), hits(selected - before), hits(before - selected))


if __name__ == "__main__":
    main()
