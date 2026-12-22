"""Build the standalone, dependency-free R12 report from the checked-in evidence."""

import csv
import json
from collections import Counter
from pathlib import Path

from scripts.data.summarize_r12_balance import ROOT, load, switched, predicts


def table(tag):
    with ROOT.with_suffix("." + tag + ".csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def main():
    groups, _, probes = load(ROOT.with_suffix(".zip"))
    bins = Counter()
    for (d, t, g, k), rows in groups.items():
        if t != "grid":
            continue
        for r in rows:
            if r["rho"] is None:
                continue
            cat = (
                ("hit" if r["pred"] == r["actions"][2] else "miss")
                if switched(r)
                else ("fp" if predicts(r) else "same")
            )
            bins[d, round(r["rho"], 3), round(r["omega"], 3), cat] += 1
    archive = json.loads(Path("docs/evidence/r12-weka-ssd.audit.json").read_text("utf8"))
    gains = [0.0] * 16
    for a in archive:
        if a["source"] == "062126-row-4.json" and a["offset"] == 396:
            for sw in a["switches"]:
                if sw["index"] == 398:
                    gains[a["factor"] - 1] = sw["isolated_change_savings_ms"][2]
    assert sum(x > 0 for x in gains) == 9
    source = {
        "intGain": gains,
        "summary": table("summary"),
        "queue": table("queue"),
        "audit": table("audit"),
        "points": [(*k, n) for k, n in bins.items()],
        "probes": probes,
    }
    for d in ("weka", "bailian", "hold"):
        length = sum(x[-1] for x in source["points"] if x[0] == d)
        assert length == sum(
            int(r["total"])
            for r in source["audit"]
            if r["dataset"] == d and r["scope"] in ("I", "II", "III")
        )
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8-sig")
    output = template.replace("/*DATA*/", json.dumps(source, separators=(",", ":"), ensure_ascii=False))
    Path("docs/r12-balance.html").write_text(output, encoding="utf8")
    print(len(bins), "point groups;", len(output), "characters")


if __name__ == "__main__":
    main()
