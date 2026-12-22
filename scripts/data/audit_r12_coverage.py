"""R12-ANA-05: post-hoc predictions on archived Entry decision states, not a policy."""
import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from scripts.data.study_r12_balance import inputs, make

E = Path("docs/evidence")


def audit():
    stats = defaultdict(Counter)
    with ZipFile(E / "r12-balance.zip") as archive:
        for filename, digest in json.loads(archive.read("inputs.json"))["hashes"].items():
            assert sha256(Path(filename).read_bytes()).hexdigest() == digest, filename
        for n, (meta, tr) in enumerate(inputs()):
            f = json.loads(archive.read(f"frames/{n:03}.json"))
            assert list(meta) == f["meta"]
            ds = meta[0]
            cases = {key: make(tr, ds == "weka", key, 1, 1)
                     for key in ("grid", "budget", "payload")}
            ex = cases["grid"]
            suffix = [{c: float(ex.recompute(i, c)) for c in opts}
                      for i, opts in enumerate(ex.eligible)]
            capacity = {key: [{c for c in opts if model.size(
                set(model.candidates[i][c]) - model.initial) <= model.budget}
                for i, opts in enumerate(model.eligible)] for key, model in cases.items()}
            for batch in f["data"]:
                test = batch["test"]
                label = "grid" if test == "grid" else f"{test}-{batch['K']:g}"
                fits = capacity.get(test, capacity["grid"])
                previous = []
                assert len(batch["rows"]) == len(suffix)
                for i, r in enumerate(batch["rows"]):
                    assert r["id"] == ex.requests[i]["id"] and 0 <= r["ahead"] <= i
                    head = r["head_ms"]
                    # Head slack accounts only for a running head. No service completions used.
                    extra = sum(previous[i - r["ahead"] + 1:i])

                    def choose(w, check):
                        def score(row):
                            c, calc, move = row
                            covered = w if not check or c in fits[i] else 0
                            return calc + max(0, move - covered), -c
                        return min(r["cm"], key=score)[0]

                    guesses = {
                        "head": choose(head, False),
                        "instant": choose(head * r["fits"], False),
                        "capacity": choose(head, True),
                        "prefix": choose(head + extra, True),
                    }
                    _, local, entry = r["actions"]
                    assert choose(0, False) == local and guesses["head"] == r["pred"]
                    for model, p in guesses.items():
                        stats[ds, label, model].update(
                            n=1, changes=entry != local, predicted=p != local,
                            hits=p == entry != local, missed=p == local != entry,
                            false_alarm=p != local == entry, wrong_target=len({p, local, entry}) == 3,
                            errors=p != entry,
                            head_fixed=p == entry != guesses["head"],
                            head_broken=p != entry == guesses["head"])
                    previous.append(suffix[i][entry] / batch["g"])
    assert n + 1 == 183
    assert sum(v["n"] for (d, t, m), v in stats.items() if t == "grid" and m == "head") == 47700
    assert sum(v["n"] for (d, t, m), v in stats.items() if m == "head") == 1590 * 42
    for v in stats.values():
        assert v["errors"] == v["missed"] + v["false_alarm"] + v["wrong_target"]
        assert v["changes"] == v["hits"] + v["missed"] + v["wrong_target"]
    with (E / "r12-coverage.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["dataset", "test", "model", *next(iter(stats.values())).keys()])
        for key in sorted(stats):
            writer.writerow([*key, *stats[key].values()])


def placement_check():
    from fractions import Fraction as F
    from scripts.data.study_r12_balance import bl, MODEL, TRACE_DIR, score

    layouts = [("split", F(1)), ("ssd", F(1))]
    plan = None
    for _, layout, _, data in bl.window_data(TRACE_DIR, bl.TRACES[2], [481], bl.read(bl.FIXTURE), MODEL, layouts):
        ex = bl.make_experiment(bl.read(bl.FIXTURE), MODEL, data, "ssd", 12, 176)
        if plan is None:
            res = ex.run("snapshot-screened", score_candidate=score(False), screen_mode="unsettled",
                         queue_horizon=4, screen_search="entry-replay")
            plan = list(res["boundaries_tokens"])
            assert len(plan) == 94 and plan[7:9] == [1024, 2560]
        shallow = plan.copy()
        shallow[7] = 512
        a = ex.run("fixed", boundaries=plan)["completion_ms"]
        b = ex.run("fixed", boundaries=shallow)["completion_ms"]
        diff = [float(y - x) for x, y in zip(a, b, strict=True)]
        print(layout, "shallow minus deep: B, C, total, mean", diff[7], diff[8], sum(diff), sum(diff)/94)


if __name__ == "__main__":
    audit()
    placement_check()
