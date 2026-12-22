"""Audit all common-anchor windows with an entry/local difference in R12.

Counterfactual: preserve requests, costs and placement; separate arrivals by 60 s.
The offline enumeration is conditional on the selected four-request windows.
"""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.data.study_r12_weka_ssd import SPEC, common, branches, scaled


@lru_cache(maxsize=8)
def load_rows(file, digest):
    path = Path('data/raw/weka') / file
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Weka source mismatch')
    return sorted(common.flatten(common.read(path)['rows'][0]['row']), key=lambda row: row['t'])


def audit(frame, source, spec, factor):
    rows = load_rows(source['source'], source['sha256'])
    start = frame['offset']
    view = rows[start-common.HISTORY:start+common.ONLINE]
    trace, scope = common.make_case(view, common.terminal(view), spec, scaled(factor))
    exp = common.ReferenceTailExperiment(trace, spec)
    serial = branches.serial_control(trace, spec)
    entry = frame['out']['entry-replay']['boundaries']
    local = frame['out']['local-cost']['boundaries']
    fixed = exp.run('fixed', boundaries=entry)
    offline = exp.offline()
    if [float(t-a) for t, a in zip(fixed['completion_ms'], exp.arrivals, strict=True)] != frame['out']['entry-replay']['response_ms']:
        raise ValueError('fixed replay mismatch')
    base = exp.run('fixed', boundaries=local)
    switches = []
    for i, (a, b) in enumerate(zip(local, entry, strict=True)):
        if a == b:
            continue
        transfers = [{key: float(v) if key.endswith('_ms') else v for key, v in event.items() if key != 'object'}
                     for event in fixed['transfers'] if event['request'] == str(i)]
        forced = exp.run('fixed', boundaries=[b if j == i else x for j, x in enumerate(local)])
        switches.append(dict(index=start+i, before=a, after=b, transfers=transfers,
                             entry_wait_ms=float(fixed['queue_wait_ms'][i]),
                             compute_before_ms=float(exp.recompute(i, a)), compute_after_ms=float(exp.recompute(i, b)),
                             isolated_change_savings_ms=[float(t-u) for t, u in zip(base['completion_ms'], forced['completion_ms'], strict=True)]))
    return dict(factor=factor, source=source['source'], offset=start, scope=scope,
                arrivals_ms=list(map(float, exp.arrivals)), lengths=exp.lengths,
                local=local, entry=entry, serial_local=serial['local-cost']['boundaries'],
                serial_entry=serial['entry-replay']['boundaries'], switches=switches,
                enumerated=offline['combinations_evaluated'], optimal=offline['offline_optima'],
                entry_gap_ms=float(fixed['response_sum_ms']-offline['response_sum_ms']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    spec = common.read(SPEC)['models'][0]
    records = []
    with ZipFile(args.archive) as z:
        for factor in range(1, 17):
            for group in ['pilot', 'confirmation']:
                data = json.loads(z.read(f'{factor:02d}/{group}.json'))
                sources = {s['trace']: s for s in data['source_manifest']}
                for frame in data['frames']:
                    out = frame['out']
                    if out['local-cost']['boundaries'] != out['entry-replay']['boundaries']:
                        records.append(audit(frame, sources[frame['trace']], spec, factor))
    args.archive.with_suffix('.audit.json').write_text(json.dumps(records, indent=2)+'\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
