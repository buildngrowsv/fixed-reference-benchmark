"""Rebuild the statistical results from the released loss arrays with NumPy on CPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import fmean
import hashlib
import json
import math

import numpy as np
from e6 import analyze, analyze_sources, check_contrasts, check_sources

HERE = Path(__file__).resolve().parent


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((HERE / name).read_bytes())


def same(a, b, path="result"):
    if isinstance(a, dict):
        need(isinstance(b, dict) and a.keys() == b.keys(), path)
        for key in a:
            same(a[key], b[key], path + "/" + str(key))
    elif isinstance(a, list):
        need(isinstance(b, list) and len(a) == len(b), path)
        for x, y in zip(a, b):
            same(x, y, path)
    elif type(a) is float:
        need(math.isfinite(a) and abs(a - b) < 1e-12, path)
    else:
        need(a == b, path)


def encode(x):
    return (json.dumps(x, indent=2, allow_nan=False) + "\n").encode()


def verify():
    panels, split, expected = map(read, ("scores.json", "split.json", "summary.json"))
    sources = read("e6/hashes.json")
    same(sources, split["data"])
    runs = {f"e6-{size}-{arm}-s{seed}" for size, seed in analyze.TRIALS for arm in analyze.ARMS}
    need(runs == set(panels) == set(read("throughput.json")), "models")
    need(len({p["replay"]["model_sha256"] for p in panels.values()}) == 15, "model reuse")
    need(all(0 < x < 1e6 for x in read("throughput.json").values()), "rates")
    need(split["unique_endpoint_rows"] == 144 and split["endpoint_rows_in_monitor"] == 0,
         "window inventory")
    masks = {}
    for n, record in split["matched_rows"].items():
        masks[n] = {}
        for lang in analyze.DOMAINS:
            rows = record[lang]
            need(rows == sorted(set(rows)) and all(16 <= j < 64 for j in rows), "row mask")
            if n == "513":
                need(not rows, "full overlap")
            masks[n][lang] = [{"matched": int(i in rows)} for i in range(64)]
    audit = {"data": sources, "matches": masks}
    count, errors, worst = 0, [], 0.
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for name in sorted(runs):
            d = root / name
            d.mkdir()
            rec = panels[name]
            for key in ("spec", "result", "windows", "replay"):
                (d / (key + ".json")).write_bytes(encode(rec[key]))
            (d / "revision.txt").write_text(analyze.REVISION + "\n")
            r = rec["replay"]
            need(r["tolerance"] == 2e-5 and r["verified"] and not r["fixture"], "replay")
            need(hashlib.sha256(encode(rec["windows"])).hexdigest() == r["endpoint_sha256"],
                 "endpoint digest")
            for case in r["cases"].values():
                count += case["n"]
                worst = max(worst, case["max_abs"])
        need(count == 5760, "score count")
        verdicts = {}
        for size, seed in analyze.TRIALS:
            key = f"{size}-s{seed}"
            x = analyze.collect(root, size, seed, sources)
            other = check_contrasts.calculate(root, audit, size, seed, list(analyze.ARMS))
            for scope, cutoff in (("primary", None), ("exclude64", "64"), ("exclude32", "32")):
                keep = np.ones((3, 48), dtype=bool)
                if cutoff:
                    for i, lang in enumerate(analyze.DOMAINS):
                        for j in split["matched_rows"][cutoff][lang]:
                            keep[i, j - 16] = False
                result = analyze.analyze(x, keep)
                same(result, expected["primary_comparisons"][key][scope])
                same(result["windows"], other[scope]["windows"])
                for k, row in result["contrasts"].items():
                    v = other[scope]["contrasts"][k]
                    same(row, v)
                    errors.extend([abs(row["nats"] - v["nats"]),
                                   *(abs(a-b) for a,b in zip(row["interval95"], v["interval95"])),
                                   *(abs(row["domains"][l] - v["domains"][l]) for l in analyze.DOMAINS)])
                verdicts.setdefault(scope, {})[key] = result
        same({s: analyze.classify(v) for s, v in verdicts.items()}, expected["verdict"])
        need(len(errors) == 720 and max(errors) < 1e-12, "paired bootstrap")
    controls = [panels[f"e6-1b-learned-s{seed}"] for seed in (61, 62)]
    for rec in controls:
        for mode, row in rec["windows"].items():
            original = np.array([row[k] for k in analyze.DOMAINS])
            delta = np.abs(original - rec["replay"]["windows"][mode])
            need(delta.max() <= 2e-5, "source reference")
            same(float(delta.max()), rec["replay"]["cases"][mode]["max_abs"])
    replay = [c["replay"] for c in controls]
    frozen = analyze_sources.analyze(*replay, audit)
    frozen = json.loads(encode(frozen))
    same(frozen, expected["frozen_interventions"])
    check = check_sources.verify(replay, split, frozen)
    need(check["quantities"] == 486 and check["max_abs_error"] < 1e-12, "control estimates")
    print(f"{count} original scores. Maximum recorded replay error {worst:.3g}")
    print(f"CPU checks passed for {len(errors)} primary and {check['quantities']} secondary values.")
    print(expected["verdict"])
    for seed in ("61", "62"):
        native = verdicts["primary"][f"1b-s{seed}"]["means"]
        print("Seed", seed, {a: round(native[a + ".native"], 6) for a in analyze.ARMS})
        a = frozen["primary"]["seeds"][seed]
        print("Recovered fraction", a["ratio"], a["ratio_interval"])
        for k in ("off", "attenuate", "magnitude_only", "direction_only", "restored"):
            print(k, a["delta"][k]["mean"], a["delta"][k]["interval"])
        rows = read("junctions.json")[seed]
        need([v["depth"] for v in rows] == [4,8,12,16], "junctions")
        for row in rows:
            need(abs(sum(row["weights"]) - 1) < 1e-6 and min(row["weights"]) >= 0, "weights")
        print("Mean embedding coefficient and relative RMS",
              fmean(r["weights"][0] for r in rows), fmean(r["signal_to_residual"][0] for r in rows))
    print(frozen["primary"]["decision"])


if __name__ == "__main__":
    verify()
