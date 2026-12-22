"""Reproduce the slide 30 horizon ablation using the original R12 inputs."""

import json
from collections import defaultdict
from fractions import Fraction
from math import fsum
from zipfile import ZipFile

from scripts.data.study_r12_balance import inputs, make, score


def main():
    results = defaultdict(list)
    with ZipFile("docs/evidence/r12-balance.zip") as archive:
        for index, (meta, trace) in enumerate(inputs()):
            frame = json.loads(archive.read(f"frames/{index:03}.json"))
            assert frame["meta"] == list(meta)
            group = meta[0]
            weka = group == "weka"
            for cell in frame["data"]:
                if cell["test"] != "grid" or cell["g"] != 1 or cell["k"] not in (1, 4, 16):
                    continue
                k = int(cell["k"])
                ex = make(trace, weka, "grid", Fraction(1), Fraction(k))
                options = dict(score_candidate=score(weka), screen_mode="unsettled",
                               screen_search="entry-replay" if weka else "entry")
                four = ex.run("snapshot-screened", queue_horizon=4, **options)
                solo = ex.run("snapshot-screened", queue_horizon=None, **options)
                assert four["boundaries_tokens"] == [r["actions"][2] for r in cell["rows"]]
                for row, action, end, other in zip(
                    cell["rows"], solo["boundaries_tokens"], four["completion_ms"],
                    solo["completion_ms"], strict=True
                ):
                    results[group, k].append((row["later"] > 0, row["actions"][2] != action,
                                              float(other - end)))
    print("dataset,k,n,with_followers,changed,solo_minus_four_ms")
    for (group, k), records in sorted(results.items()):
        visible, changed, delta = zip(*records, strict=True)
        print(group, k, len(records), sum(visible), sum(changed), f"{fsum(delta)/len(delta):.6f}", sep=",")
    assert len(results) == 9 and sum(map(len, results.values())) == 4770


if __name__ == "__main__":
    main()
