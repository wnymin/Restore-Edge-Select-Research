"""R12-ANA-05: post-hoc check of an unshared prefetch in Bailian Trace B."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.data.study_r12_balance import inputs, make, score

ROOT = Path("docs/evidence")


def check():
    with ZipFile(ROOT / "r12-balance.zip") as z:
        for name, digest in json.loads(z.read("inputs.json"))["hashes"].items():
            assert sha256(Path(name).read_bytes()).hexdigest() == digest, name
        frame = json.loads(z.read("frames/180.json"))
    meta, tr = next((m, t) for m, t in inputs() if list(m) == frame["meta"])
    assert meta[0] == "hold" and meta[2] == 440
    rows = next(b["rows"] for b in frame["data"] if (b["test"], b["g"], b["k"]) == ("grid", 1, 16))
    i = next(j for j, row in enumerate(rows) if row["id"] == "333")
    r = rows[i]
    assert [row["id"] for row in rows[i-2:i+1]] == ["330", "332", "333"]
    assert r["ahead"] == 2 and r["pair_only"] and r["actions"] == [512, 0, 512]
    ex = make(tr, False, "grid", 1, 16)
    plan = [row["actions"][2] for row in rows]
    deep = ex.run("snapshot-screened", score_candidate=score(False), screen_mode="unsettled",
                  screen_search="entry", queue_horizon=4)
    assert deep["boundaries_tokens"] == plan
    assert all(abs(float(x-t)-row["ms"][2]) < 1e-6 for x,t,row in
               zip(deep["completion_ms"], ex.arrivals, rows, strict=True))
    assert ex.run("local-cost")["boundaries_tokens"] == [row["actions"][1] for row in rows]
    shallow = ex.run("fixed", boundaries=plan[:i]+[0]+plan[i+1:])
    deps = [set(ex.candidates[j][p]) for j,p in enumerate(plan)]
    assert not deps[i-2] and not deps[i-1]
    assert not deps[i].intersection(ex.initial)
    assert not any(deps[i] & objs for j, objs in enumerate(deps) if j != i)
    assert ex.size(deps[i]) <= ex.budget and r["fits"] and not r["active"]
    ev = [t for t in deep["transfers"] if t["object"] in deps[i]]
    assert all(t["request"] == r["id"] and t["mode"] == "prefetch" for t in ev)
    assert sorted(t["object"] for t in ev) == sorted(deps[i])
    base = ev[0]["start_ms"]
    head = r["head_ms"]
    mid = float(ex.recompute(i-1, plan[i-1]))
    D, M = r["D"], r["M"]
    assert M-head > D and head+mid > M

    def time(x):
        return float(x-base)

    def series(run):
        return [dict(id=rows[j]["id"], point=run["boundaries_tokens"][j],
                     dependencies=sorted(ex.candidates[j][run["boundaries_tokens"][j]]),
                     start_compute=time(run["completion_ms"][j-1]+run["head_to_compute_ms"][j]),
                     completion=time(run["completion_ms"][j]),
                     head_wait=float(run["head_to_compute_ms"][j]))
                for j in range(i-2,i+1)]

    d, s = series(deep), series(shallow)
    overlap = sum(max(0, min(time(t["end_ms"]),d[1]["completion"]) -
                      max(time(t["start_ms"]),d[1]["start_compute"])) for t in ev)
    delta = s[2]["completion"]-d[2]["completion"]
    assert d[0]["start_compute"] == 0 and d[0]["completion"] < time(ev[-1]["end_ms"]) < d[1]["completion"]
    assert d[2]["head_wait"] == 0 and overlap > 0 and delta > 0
    assert abs(delta-r["entry_fixed_ms"]) < 1e-6
    return dict(meta=meta, frame=180, g=1, k=16, index=i, request=r["id"],
                unit="ms relative to first prefetch of 333", requests=len(rows),
                head=head, middle=mid, W=head+mid, D=D, M=M, deep=d, shallow=s,
                prefetch=[dict(obj=t["object"],path=t["path"],start=time(t["start_ms"]),
                               end=time(t["end_ms"])) for t in ev],
                overlap_middle=overlap, target_gain=delta,
                prior_delay=d[1]["completion"]-s[1]["completion"],
                overlap_slowdown=tr.get("overlap_slowdown"))


if __name__ == "__main__":
    result = json.dumps(check(), indent=2) + "\n"
    (ROOT / "r12-unshared.json").write_text(result, encoding="utf-8", newline="\n")
