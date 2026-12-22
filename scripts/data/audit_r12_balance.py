"""Post-hoc R12-CPU-06. Queue decomposition; deterministic comparisons exclude profiling."""

import argparse
import json
from statistics import fmean
from zipfile import ZipFile

from scripts.data.study_r12_balance import inputs, make, score
from scripts.data.summarize_r12_balance import ROOT, save, load


def check(a, b):
    def strip(z, key):
        data = json.loads(z.read(key))
        for rows in ([data] if isinstance(data, list) else [f["rows"] for f in data["data"]]):
            for r in rows:
                del r["ns"], r["paid"]
        return data

    with ZipFile(a) as x, ZipFile(b) as y:
        assert x.namelist() == y.namelist()
        for name in x.namelist():
            if name != "inputs.json":
                assert strip(x, name) == strip(y, name), name
        print("All deterministic fields match")


def measure():
    archive = load(ROOT.with_suffix(".zip"))[0]
    rows = {}
    case = []
    for (d, src, offset, *_), tr in inputs():
        weka = d == "weka"
        for k in (4, 12, 16):
            if k == 16 and (d != "hold" or offset != 442):
                continue
            for label in (["base"] if k == 16 else ["base", "serial", "budget"]):
                data = (
                    tr
                    if label != "serial"
                    else dict(
                        tr, requests=[dict(r, arrival_ms=i * 60000) for i, r in enumerate(tr["requests"])]
                    )
                )
                ex = make(data, weka, label, 1, k)
                opts = dict(
                    score_candidate=score(weka),
                    screen_mode="unsettled",
                    queue_horizon=4,
                    screen_search="entry-replay" if weka else "entry",
                )
                runs = [ex.run("longest"), ex.run("local-cost"), ex.run("snapshot-screened", **opts)]
                key = (d, "budget" if label == "budget" else "reference" if k == 12 else "grid", 1, k)
                match = [r for r in archive[key] if r["source"] == src and r["offset"] == offset]
                for j, run in enumerate(runs):
                    for i, (a, b) in enumerate(zip(ex.arrivals, run["completion_ms"], strict=True)):
                        q = run["queue_wait_ms"][i]
                        h = run["head_to_compute_ms"][i]
                        c = b - a - q - h
                        assert c >= 0 and a + q + h + c == b
                        if label != "serial":
                            assert (
                                match[i]["ms"][j] == float(b - a)
                                and match[i]["actions"][j] == run["boundaries_tokens"][i]
                            )
                        if k == 16 and ex.requests[i]["id"] == "321":
                            events = [
                                (t["path"], float(t["start_ms"] - a), float(t["end_ms"] - a))
                                for t in run["transfers"]
                                if t["request"] == "321"
                            ]
                            case.append(
                                dict(
                                    policy=j,
                                    chosen=run["boundaries_tokens"][i],
                                    queue=float(q),
                                    head=float(h),
                                    suffix=float(c),
                                    response=float(b - a),
                                    events=events,
                                    pair_dependencies=[
                                        list(ex.candidates[u][run["boundaries_tokens"][u]])
                                        for u in (i - 1, i)
                                    ],
                                    shared_history=[
                                        dict(
                                            request=t["request"],
                                            object=t["object"],
                                            mode=t["mode"],
                                            start=float(t["start_ms"]),
                                            end=float(t["end_ms"]),
                                        )
                                        for t in run["transfers"]
                                        if t["request"] in ("320", "321")
                                        and t["object"] in ex.candidates[i][512]
                                    ],
                                    diagnosis=match[i],
                                )
                            )
                        if k != 16:
                            rows.setdefault((d, k, label, j), []).append(
                                [float(x) for x in (q, h, c, b - a)] + [run["boundaries_tokens"][i]]
                            )
    result = []
    for (d, k, label, j), values in rows.items():
        q, h, c, t, actions = zip(*values, strict=True)
        prev = rows[d, k, label, max(0, j - 1)]
        result.append(
            dict(
                dataset=d,
                k=k,
                test=label,
                policy=["longest", "local", "entry"][j],
                n=len(t),
                queued=sum(x > 0 for x in q),
                queue=fmean(q),
                head=fmean(h),
                compute=fmean(c),
                response=fmean(t),
                changes=sum(x != y[4] for x, y in zip(actions, prev, strict=True)),
                slower=sum(x - y[3] > 1e-8 for x, y in zip(t, prev, strict=True)),
            )
        )
    save("queue", result)
    ROOT.with_suffix(".case.json").write_text(json.dumps(case, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        check(*args.compare)
    else:
        measure()
