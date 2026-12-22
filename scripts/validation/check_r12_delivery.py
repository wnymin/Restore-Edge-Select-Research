"""Check R12 defense statistics offline, without modifying archived evidence."""

import csv
import json
from hashlib import sha256
from itertools import product
from math import floor, fsum, isclose
from pathlib import Path
from zipfile import ZipFile

from scripts.data.summarize_r12_balance import load, summarize

EVIDENCE = Path("docs/evidence")


def table(name):
    with (EVIDENCE / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def key(row):
    return row["dataset"], float(row["g"]), float(row["k"])


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def main():
    archive = EVIDENCE / "r12-balance.zip"
    with ZipFile(archive) as source:
        for filename, digest in json.loads(source.read("inputs.json"))["hashes"].items():
            check(sha256(Path(filename).read_bytes()).hexdigest() == digest, filename)
        check(sum(n.startswith("frames/") for n in source.namelist()) == 183, "frame count")

    groups, _, _ = load(archive)
    summaries = table("r12-balance.summary.csv")
    bounds = table("r12-balance.bounds.csv")
    grid = {key(r): r for r in summaries if r["test"] == "grid"}
    expected = set(product(("weka", "bailian", "hold"), (.5, 1, 2, 4, 8), (.5, 1, 2, 4, 8, 16)))
    check(len(groups) == len(summaries) == 126, "archive size")
    check(len(bounds) == 90 and set(grid) == set(map(key, bounds)) == expected, "grid")
    for stored in summaries:
        dataset, g, k = key(stored)
        cell = dataset, stored["test"], g, k
        fresh = summarize(cell, groups[cell])
        for field, value in fresh.items():
            if isinstance(value, (float, int)):
                ok = isclose(float(stored[field]), value, abs_tol=1e-8, rel_tol=1e-10)
            else:
                ok = stored[field] == (value or "")
            check(ok, (cell, field))

    for row in bounds:
        cell = key(row)
        base = grid[cell]
        check(row["n"] == base["total"], cell)
        for arm in ("local", "entry"):
            total = float(base[arm + "_avg"]) * int(row["n"])
            check(isclose(total, float(row[arm + "_ms"]), abs_tol=1e-6), (cell, arm))
        lo, hi = float(row["opt_lo"]), float(row["opt_hi"])
        check(lo <= hi + 1e-6 and hi <= float(row["entry_ms"]) + 1e-6, cell)
        check(isclose(float(row["local_ms"]) - lo, float(row["space_max"]), abs_tol=1e-6), cell)

    count = sum(int(r["n"]) for r in bounds)
    exact = sum(int(r["exact"]) for r in bounds)
    windows = sum(int(r["windows"]) for r in bounds)
    wins = sum(float(r["gain"]) > 1e-6 for r in bounds)
    check((count, exact, windows, wins) == (47700, 5418, 5490, 23), "slide 23 counts")
    local = fsum(float(r["local_ms"]) for r in bounds)
    gain = local - fsum(float(r["entry_ms"]) for r in bounds)
    space = fsum(float(r["space_max"]) for r in bounds)
    pct = 100 * gain / local
    lower = floor(10000 * gain / space) / 100
    check((round(gain/count, 2), round(pct, 2), lower) == (66.39, 1.73, 78.36), "slide 23 gains")
    print(f"{wins}/90 wins, {count} replays, {exact}/{windows} exact")
    print(f"Mean gain {gain/count:.2f} ms ({pct:.2f}%), offline gap closed >= {lower:.2f}%")

    hold, = [r for r in table("r12-coverage.csv")
             if (r["dataset"], r["test"], r["model"]) == ("hold", "grid", "prefix")]
    check(int(hold["changes"]) == sum(int(r["real"]) for k, r in grid.items() if k[0] == "hold"),
          "holdout changes")
    check([int(hold[k]) for k in ("hits", "missed", "false_alarm")] == [483, 23, 54], "slide 28")
    followers = table("r12-followers.csv")
    totals = [sum(int(r[k]) for r in followers) for k in ("n", "with_followers", "changed")]
    check(totals == [4770, 2472, 1], "slide 30")
    print("R12 archive checks passed.")


if __name__ == "__main__":
    main()
