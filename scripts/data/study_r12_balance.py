"""R12-CPU-03..05. Paired speed interventions; no changes to the executor or policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from itertools import product
import json
from math import prod
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from restore_edge_select.live_snapshot import _score
from scripts.data.study_r12_equal_cost import MODEL, TRACE_DIR, WEKA, W, bl, predict, wk
from scripts.data.audit_r12_weka_ssd import load_rows

PLAN = Path("docs/r12-balance-plan.md")
PLAN_HASH = "a9f17f6bf0b432b8bdbf0bb7eb6f9da7844266d7507965dd8b251d4215cdfcfd"
GRID = sorted(
    product((F(1, 2), 1, 2, 4, 8), (F(1, 2), 1, 2, 4, 8, 16)), key=lambda x: (sum(y != 1 for y in x), x)
)  # (compute speed, SSD TIME)


def levels():
    for g, k in GRID:
        yield "grid", g, k
    yield "clock", 2, F(1, 2)
    for k in (4, 12):
        for test in ("reference", "dense", "budget", "payload", "io", "all"):
            if test in ("io", "all"):
                yield test, 2, k // 2
            elif k != 4 or test != "reference":
                yield test, 1, k


def inputs():
    bl.verify_traces(TRACE_DIR)
    with ZipFile(WEKA) as z:
        for group in ("pilot", "confirmation"):
            archive = json.loads(z.read(f"01/{group}.json"))
            sources = {x["trace"]: x for x in archive["source_manifest"]}
            for n, frame in enumerate(archive["frames"]):
                source = sources[frame["trace"]]
                rows = load_rows(source["source"], source["sha256"])
                i = frame["offset"]
                view = rows[i - 8 : i + 4]
                tr, scope = wk.common.make_case(view, wk.common.terminal(view), MODEL, wk.scaled(1))
                assert scope == frame["scope"]
                yield ("weka", source["source"], i, scope, group, n), tr
    for name in bl.TRACES:
        wins = [105, 106, 107] + ([440, 441, 442] if name == bl.TRACES[2] else [])
        for i, _, _, data in bl.window_data(
            TRACE_DIR, name, wins, bl.read(bl.FIXTURE), MODEL, [("ssd", F(1))]
        ):
            yield ("hold" if i >= 440 else "bailian", name, i, "4k", "", 0), bl.make_experiment(
                bl.read(bl.FIXTURE), MODEL, data, "ssd", 1, 128
            ).trace


def make(tr, weka, test, g, k):
    model = MODEL
    cost = tr["cost"].copy()
    sync = test in ("clock", "io", "all")
    for path in ("ram_to_device", "ssd_to_device", "device_copy"):
        if path not in cost:
            continue
        mult = k if path == "ssd_to_device" else F(1, g) if sync else 1
        p = cost[path]
        cost[path] = dict(
            p, startup_ms=str(F(p["startup_ms"]) * mult), bytes_per_ms=str(F(p["bytes_per_ms"]) / mult)
        )
    time = F(1, 4) if test == "dense" else F(1, g) if test in ("clock", "all") else 1
    requests = [dict(r, arrival_ms=str(F(r["arrival_ms"]) * time)) for r in tr["requests"]]
    trace = dict(tr, cost=cost, requests=requests)
    if test == "payload":
        half = MODEL["payload"]["checkpoint_bytes"] // 2
        model = dict(MODEL, payload=dict(MODEL["payload"], checkpoint_bytes=half))
        trace["objects"] = [
            dict(o, bytes=half) if o["kind"] == "recurrent_and_conv_checkpoint" else o
            for o in tr["objects"]
        ]
    base = wk.common.ReferenceTailExperiment if weka else bl.Experiment

    class Scaled(base):
        def recompute(self, i, c):
            return super().recompute(i, c) / g

    ex = Scaled(trace, model) if weka else Scaled(trace, model, 128)
    if test == "budget":
        ex.budget = F(ex.budget, 2)
    return ex


def costs(ex, i):
    out = {}
    for c in ex.eligible[i]:
        deps = ex.candidates[i][c]
        calc = ex.recompute(i, c)
        if 0 < c < ex.lengths[i] and deps[-1] in ex.initial:
            calc += ex.path_time("device_copy", ex.objects[deps[-1]]["bytes"])
        move = sum((ex.transfer_time(o) for o in set(deps) - ex.initial), F(0))
        out[c] = calc, move
    return out


def score(weka):
    return _score if weka else lambda row: predict("fifo_snapshot", row)


def observations(ex, weka, entry):
    states = []

    def inspect(
        i,
        c,
        now,
        head,
        arrived,
        selected,
        admitted,
        ready,
        running,
        deps,
        start,
        copy_end,
        active,
        transfer_start,
    ):
        assert i == len(states) and c == entry[i]
        # Conservative proxy: only ongoing suffix work. Never read the actual head end time.
        slack = F(0)
        if running and head < i:
            slack = max(F(0), ex.recompute(head, selected[head]) - max(0, now - copy_end))
        occupied = set().union(*admitted.values())
        fits = ex.size(occupied | (set(ex.candidates[i][max(ex.eligible[i])]) - ex.initial)) <= ex.budget
        states.append((slack, i - head, int(active is not None), int(fits), arrived - i - 1))

    ex._run(
        "snapshot-screened",
        0,
        None,
        10000,
        len(entry),
        score_candidate=score(weka),
        screen_mode="unsettled",
        queue_horizon=4,
        screen_search="entry",
        cached_costs=weka,
        committed_choices=weka,
        scalar_replay=weka,
        decision_observer=inspect,
    )
    assert len(states) == len(entry)
    return states


def diagnose(ex, i, state, a, entry, actual):
    w, ahead, active, fits, later = state
    cm = costs(ex, i)

    def total(c, cover):
        calc, move = cm[c]
        return calc + max(0, move - cover)

    def choose(cover):
        return min(cm, key=lambda c: (total(c, cover), -c))

    assert choose(0) == a
    p = choose(w)
    b = entry[i]

    # Isolated effect, not the closed-loop delta. Preserve all other Entry actions.
    def forced(c):
        if c == b:
            return actual
        plan = entry.copy()
        plan[i] = c
        return ex.run("fixed", boundaries=plan)["completion_ms"][i]

    base = forced(a)
    pred = total(a, w) - total(p, w)
    measured = base - forced(p) if p != a else 0
    # Plot a predeclared pair, not the winners: deepest ready candidate vs deepest possible.
    u = max(c for c in cm if not cm[c][1])
    v = max(cm)
    d = cm[u][0] - cm[v][0]
    m = cm[v][1]
    return dict(
        pred=p,
        n=len(cm),
        head_ms=float(w),
        ahead=ahead,
        active=active,
        fits=fits,
        later=later,
        pred_ms=float(pred),
        pred_fixed_ms=float(measured),
        entry_fixed_ms=float(base - actual),
        shallow=u,
        deep=v,
        D=float(d),
        M=float(m),
        gap=v - u,
        rho=float(m / d) if d > 0 and m else None,
        omega=float(w / d) if d > 0 and m else None,
        pair_only=len(cm) == 2,
        cm=[[c, float(x), float(y)] for c, (x, y) in cm.items()],
    )


def run(tr, weka, test, g, k):
    ex = make(tr, weka, test, g, k)
    paid = g == 1 and test in ("reference", "grid") and k in (1, 4, 12, 16)
    out = dict(test=test, g=float(g), k=float(k), K=float(g * k), rows=[], offline=None)
    modes = [
        ("longest", {}),
        ("local-cost", {}),
        (
            "snapshot-screened",
            dict(
                score_candidate=score(weka),
                screen_mode="unsettled",
                queue_horizon=4,
                screen_search="entry-replay" if weka else "entry",
            ),
        ),
    ]
    runs = [ex.run(mode, profile_decisions=True, **kw) for mode, kw in modes]
    injected = [ex.run(mode, inject_measured=True, **kw) for mode, kw in modes] if paid else []
    local, entry = [x["boundaries_tokens"] for x in runs[1:]]
    states = observations(ex, weka, entry)
    assert ex.run("fixed", boundaries=entry)["completion_ms"] == runs[2]["completion_ms"]
    for i, arr in enumerate(ex.arrivals):
        row = dict(
            id=ex.requests[i]["id"],
            actions=[x["boundaries_tokens"][i] for x in runs],
            ms=[float(x["completion_ms"][i] - arr) for x in runs],
            wait=float(runs[1]["queue_wait_ms"][i]),
            ns=[x["decision_profile_ns"][i][1] for x in runs],
            paid=[float(x["completion_ms"][i] - arr) for x in injected],
        )
        row.update(diagnose(ex, i, states[i], local[i], entry, runs[2]["completion_ms"][i]))
        out["rows"].append(row)
    if weka and entry != local:
        combos = prod(map(len, ex.eligible))
        out["combos"] = combos
        if combos <= 10000:
            opt = ex.offline()["response_sum_ms"]
            out["offline"] = [float(x["response_sum_ms"] - opt) for x in runs]
            assert min(out["offline"]) >= 0
    return out


def work(item):
    meta, tr = item
    weka = meta[0] == "weka"
    data = [run(tr, weka, *level) for level in levels()]
    for row in data:
        if row["test"] in ("clock", "all"):
            base = next(
                r for r in data if r["g"] == 1 and r["k"] == row["K"] and r["test"] in ("grid", "reference")
            )
            for a, b in zip(base["rows"], row["rows"], strict=True):
                assert a["actions"] == b["actions"] and a["ms"] == [2 * t for t in b["ms"]]
    return dict(meta=meta, data=data)


def thresholds(tr):
    ex = make(tr, True, "grid", 1, 1)
    at = costs(ex, 2)
    lower = (at[768][0] - at[896][0] - at[896][1] + W[0]) / W[0]
    # Get the exact visible compute remainder at the 4x state for a rational tie probe.
    ex4 = make(tr, True, "grid", 1, 4)
    entry = [r["actions"][2] for r in run(tr, True, "grid", 1, 4)["rows"]]
    w = observations(ex4, True, entry)[2][0]
    upper = lower + w / W[0]
    for tag, center in [("local", lower), ("entry", upper)]:
        for side in (-1, 0, 1):
            x = center + F(side, 10000)
            r = run(tr, True, "probe", 1, x)["rows"][2]
            yield dict(tag=tag, side=side, x=str(x), value=float(x), **r)


def check_old(frames):
    with ZipFile(WEKA) as z:
        count = 0
        for k, group in product((1, 2, 4, 8, 12, 16), ("pilot", "confirmation")):
            ref = json.loads(z.read(f"{k:02}/{group}.json"))["frames"]
            for item in frames:
                *_, grp, n = item["meta"]
                if grp != group:
                    continue
                old = ref[n]["out"]
                new = next(
                    r
                    for r in item["data"]
                    if r["g"] == 1 and r["k"] == k and r["test"] in ("grid", "reference")
                )
                for j, policy in enumerate(wk.common.POLICIES):
                    assert [r["actions"][j] for r in new["rows"]] == old[policy]["boundaries"]
                    assert [r["ms"][j] for r in new["rows"]] == old[policy]["response_ms"]
                    count += len(new["rows"])
        assert count == 684 * 6 * 3
        return count


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    from hashlib import sha256

    # Windows created a CRLF only on the final line. Git stores LF.
    frozen = PLAN.read_bytes().replace(b"\r\n", b"\n").removesuffix(b"\n") + b"\r\n"
    assert sha256(frozen).hexdigest() == PLAN_HASH
    jobs = list(inputs())
    assert len(jobs) == 183
    (case,) = [tr for (_, file, i, *rest), tr in jobs if file == "062126-row-4.json" and i == 396]
    probes = list(thresholds(case))
    raw = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, v in enumerate(pool.map(work, jobs)):
            raw.append(v)
            if i % 20 == 0 or i >= 170:
                print(i, v["meta"], flush=True)
    matched = check_old(raw)
    files = [
        wk.COST,
        wk.SPEC,
        WEKA,
        bl.GRID,
        bl.IO,
        bl.OVERLAP,
        bl.FIXTURE,
        bl.MANIFEST,
        PLAN,
        Path("src/restore_edge_select/simulator.py"),
        Path(__file__),
    ]
    hashes = {str(p.resolve().relative_to(Path.cwd()).as_posix()): bl.sha256(p) for p in files}
    with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as z:
        z.writestr("inputs.json", json.dumps(dict(hashes=hashes, matched=matched)))
        z.writestr("thresholds.json", json.dumps(probes))
        for n, v in enumerate(raw):
            z.writestr(f"frames/{n:03}.json", json.dumps(v, separators=(",", ":")))
    print(matched, "matched, complete")


if __name__ == "__main__":
    main()
