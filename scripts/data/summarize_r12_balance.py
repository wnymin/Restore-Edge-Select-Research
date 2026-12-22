"""Aggregate the frozen paired R12 sweep. Run from the research repository."""

import csv
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

ROOT = Path("docs/evidence/r12-balance")


def save(tag, rows):
    with ROOT.with_suffix("." + tag + ".csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load(path):
    groups = defaultdict(list)
    offline = []
    with ZipFile(path) as z:
        probes = json.loads(z.read("thresholds.json"))
        for key in sorted(z.namelist()):
            if not key.startswith("frames/"):
                continue
            frame = json.loads(z.read(key))
            d, src, offset, scope, _, _ = frame["meta"]
            for f in frame["data"]:
                group = (d, f["test"], f["g"], f["k"])
                if "combos" in f:
                    offline.append(
                        dict(
                            dataset=d,
                            test=f["test"],
                            g=f["g"],
                            k=f["k"],
                            source=src,
                            offset=offset,
                            combinations=f["combos"],
                            **dict(zip(["long_gap", "local_gap", "entry_gap"], f["offline"] or [None] * 3))
                        )
                    )
                for r in f["rows"]:
                    r.update(source=src, scope=scope, offset=offset)
                    groups[group].append(r)
    return groups, offline, probes


def switched(r):
    return r["actions"][1] != r["actions"][2]


def predicts(r):
    return r["pred"] != r["actions"][1]


def diagnostic(rows):
    pred = [r for r in rows if predicts(r)]
    missed = [r for r in rows if switched(r) and r["pred"] != r["actions"][2]]
    hits = sum(r["pred"] == r["actions"][2] for r in pred)
    errs = [abs(r["pred_ms"] - r["pred_fixed_ms"]) for r in pred]
    return dict(
        total=len(rows),
        multi=sum(r["n"] > 1 for r in rows),
        real=sum(map(switched, rows)),
        pred=len(pred),
        hits=hits,
        wrong_target=sum(switched(r) and r["pred"] != r["actions"][2] for r in pred),
        correct=sum(r["pred"] == r["actions"][2] for r in rows),
        miss_gross=sum(r["entry_fixed_ms"] for r in missed),
        pred_mae=fmean(errs) if errs else None,
        pred_slower=sum(r["pred_fixed_ms"] < 0 for r in pred),
        pred_maxerr=max(errs, default=None),
        pred_worst=min([0] + [r["pred_fixed_ms"] for r in pred]),
        entry_slower=sum(r["entry_fixed_ms"] < 0 for r in rows),
        entry_worst=min(r["entry_fixed_ms"] for r in rows) if rows else None,
    )


def summarize(key, rows):
    d, test, g, k = key
    stat = dict(
        dataset=d, test=test, g=g, k=k, K=g * k, queued=sum(r["wait"] > 0 for r in rows), **diagnostic(rows)
    )
    for j, arm in enumerate(("long", "local", "entry")):
        vals = [r["ms"][j] for r in rows]
        stat[arm + "_avg"] = fmean(vals)
        stat[arm + "_p95"] = sorted(vals)[(95 * len(rows) + 99) // 100 - 1]
        stat[arm + "_chooser_ms"] = fmean(r["ns"][j] for r in rows) / 1e6
        if j:
            gain = [r["ms"][j - 1] - r["ms"][j] for r in rows]
            stat[arm + "_changes"] = sum(r["actions"][j] != r["actions"][j - 1] for r in rows)
            stat[arm + "_ms"] = fmean(gain)
            stat[arm + "_pct"] = 100 * sum(gain) / sum(r["ms"][j - 1] for r in rows)
            stat[arm + "_slower"] = sum(x < -1e-8 for x in gain)
            stat[arm + "_max_regression"] = max(0, -min(gain))
            stat[arm + "_paid_ms"] = (
                fmean(r["paid"][j - 1] - r["paid"][j] for r in rows) if rows[0]["paid"] else None
            )
    return stat


def compare(groups):
    pairs = []
    for x, y in combinations(sorted(groups), 2):
        d, t, g, k = x
        if d != y[0] or g * k != y[2] * y[3]:
            continue
        if not (
            t == y[1] == "grid"
            or (t in ("grid", "reference") and g == 1)
            or (y[1] in ("grid", "reference") and y[2] == 1)
        ):
            continue
        a, b = groups[x], groups[y]
        assert all(
            (i["source"], i["offset"], i["id"]) == (j["source"], j["offset"], j["id"])
            for i, j in zip(a, b, strict=True)
        )
        pairs.append(
            dict(
                dataset=d,
                K=g * k,
                test1=t,
                g1=g,
                k1=k,
                test2=y[1],
                g2=y[2],
                k2=y[3],
                n=len(a),
                **{
                    name: sum(i["actions"][idx] != j["actions"][idx] for i, j in zip(a, b))
                    for idx, name in enumerate(("long", "local", "entry"))
                }
            )
        )
    return pairs


def breakdown(groups, d):
    rows = [r for key, rs in groups.items() if key[:2] == (d, "grid") for r in rs]
    for name, cond in [
        ("all", lambda r: True),
        ("out", lambda r: r["rho"] is None),
        ("extra", lambda r: "extrapolated" in r["scope"]),
        ("short", lambda r: "short" in r["scope"]),
        ("I", lambda r: r["rho"] is not None and r["rho"] <= 1),
        ("II", lambda r: r["rho"] is not None and 1 < r["rho"] < 1 + r["omega"]),
        ("III", lambda r: r["rho"] is not None and r["rho"] > 1 and r["rho"] >= 1 + r["omega"]),
        ("one", lambda r: r["ahead"] == 1 and r["fits"] and not r["active"]),
        ("crowded", lambda r: r["ahead"] >= 2),
        ("nofit", lambda r: not r["fits"]),
        ("near", lambda r: 0 < r["gap"] <= 128),
        ("far", lambda r: r["gap"] > 128),
    ]:
        sub = [r for r in rows if cond(r)]
        if sub:
            yield dict(
                dataset=d,
                scope=name,
                **diagnostic(sub),
                unique_switched=len({(r["source"], r["offset"], r["id"]) for r in sub if switched(r)})
            )


def main():
    groups, offline, probes = load(ROOT.with_suffix(".zip"))
    save("summary", [summarize(k, v) for k, v in groups.items()])
    save("offline", offline)
    save("pairs", compare(groups))
    save("audit", [item for d in ("weka", "bailian", "hold") for item in breakdown(groups, d)])
    save("probes", [{k: v for k, v in r.items() if k not in ("cm", "paid", "ns")} for r in probes])
    save(
        "exceptions",
        [
            dict(dataset=d, g=g, k=k, **{z: v for z, v in r.items() if z not in ("paid", "ns")})
            for (d, t, g, k), rs in groups.items()
            if t == "grid"
            for r in rs
            if switched(r) or predicts(r)
        ],
    )


if __name__ == "__main__":
    main()
