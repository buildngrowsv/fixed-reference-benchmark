"""Audit the feasibility of the gate study from its saved counts alone.

Run with Python 3.12 in isolated mode. This script only reads the adjacent
count table. It never loads a model, family, logit, gate or bootstrap draw.
"""
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


DIGEST = "c74476694099e13ad7d91237045de61ae9c9a7ce5a1795ac43f3fc3be89e91d4"
FAMILIES = 128
NATIVE_MIN = 96
JOINT_MIN = 26


def require(ok, why):
    if not ok:
        raise ValueError(why)


def summarize():
    path = Path(__file__).resolve().with_name("control57-counts.csv")
    require(path.is_file() and not path.is_symlink(), "count table")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == DIGEST, "unexpected count table")
    rows = csv.DictReader(raw.decode("ascii").splitlines())
    remaining = set(product(("uniform", "varied"), ("search", "random"),
                            (71, 72), (4, 16)))
    totals = dict(correct=0, pairs=0, both=0, both_wrong=0, same=0, ties=0,
                  changes=0, flips=0, recipient=0, transfer=0, joint=0)
    caps = {}
    for row in rows:
        key = (row.pop("rates"), row.pop("placement"),
               int(row.pop("seed")), int(row.pop("gap")))
        require(key in remaining, "unrecognized or repeated cell")
        remaining.remove(key)
        n = {k: int(v) for k, v in row.items()}
        require(all(v >= 0 for v in n.values()), "negative count")
        first, second = n["first_correct"], n["second_correct"]
        both, wrong = n["both_correct"], n["both_wrong"]
        same = n["same_first"] + n["same_second"]
        tied = n["pairs_with_tie"]
        require(both + wrong + same + tied == FAMILIES, "pair partition")
        require(n["tied_questions"] == tied, "one tie per tied pair required")

        # In a tied pair, the first question alone or the second alone
        # could be correct. Count these disjoint subsets independently.
        only_first = first - both - n["same_first"]
        only_second = second - both - n["same_second"]
        require(min(only_first, only_second) >= 0, "negative subset")
        require(only_first + only_second <= tied, "inconsistent ties")
        best = both + only_first + only_second
        require(best == first + second - same - both, "pair ceiling")
        require(n["joint"] <= min(n["transfer"], n["recipient"])
                and n["recipient"] <= both and n["transfer"] <= FAMILIES,
                "saved success counts")
        require(n["strict_flips"] <= n["changed_margins"] <= 2 * FAMILIES,
                "preference counts")
        caps[" ".join(map(str, key))] = [both, best]
        for k, v in dict(correct=first + second, pairs=FAMILIES, both=both,
                         both_wrong=wrong, same=same, ties=tied,
                         changes=n["changed_margins"], flips=n["strict_flips"],
                         recipient=n["recipient"], transfer=n["transfer"],
                         joint=n["joint"]).items():
            totals[k] += v
    require(not remaining, "missing cells")
    return dict(totals=totals, questions=2 * totals["pairs"],
                both_needed_for_native=2 * NATIVE_MIN - FAMILIES,
                joint_minimum=JOINT_MIN,
                largest_strict_cap=max(x[0] for x in caps.values()),
                largest_favorable_cap=max(x[1] for x in caps.values()),
                favorable_pairs=sum(x[1] for x in caps.values()),
                strict_and_favorable_caps=caps)


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
