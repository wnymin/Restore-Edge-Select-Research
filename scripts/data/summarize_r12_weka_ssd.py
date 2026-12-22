"""Summarize R12 by policy pair, cohort, and SSD factor, without pooling variants."""
import argparse
import csv
import json
from math import ceil, fsum
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

POLICIES = ('longest', 'local-cost', 'entry-replay')


def collect(factor, group, frames, arm='out'):
    for baseline, policy in zip(POLICIES, POLICIES[1:]):
        pairs = []
        cases = []
        for frame in frames:
            base = frame[arm][baseline]
            test = frame[arm][policy]
            trace = frame['trace'] if 'trace' in frame else '062126/row-' + str(frame['row'])
            offset = frame.get('offset', frame.get('index'))
            for i, (old, new) in enumerate(zip(base['boundaries'], test['boundaries'], strict=True)):
                a, b = base['response_ms'][i], test['response_ms'][i]
                paid = base['injected_response_ms'][i] - test['injected_response_ms'][i]
                row = dict(factor=factor, group=group, baseline=baseline, policy=policy,
                           session=trace, window=offset, pos=i,
                           request=frame['requests'][i]['index'] if 'requests' in frame else offset+i,
                           before=old, after=new, base_ms=a, test_ms=b, gross_ms=a-b, injected_ms=paid,
                           base_wait=base['queue_wait_ms'][i], test_wait=test['queue_wait_ms'][i])
                pairs.append(row)
                if old != new or abs(a-b) > 1e-9:
                    cases.append(row)
        if not pairs:
            continue
        changes = [r for r in pairs if r['before'] != r['after']]
        n = len(pairs)
        summary = dict(factor=factor, group=group, baseline=baseline, policy=policy,
                       windows=len(frames), requests=n, sessions=len({r['session'] for r in pairs}),
                       changes=len(changes), changed_windows=len({(r['session'], r['window']) for r in changes}),
                       changed_sessions=len({r['session'] for r in changes}),
                       faster=sum(r['gross_ms'] > 1e-9 for r in pairs),
                       slower=sum(r['gross_ms'] < -1e-9 for r in pairs),
                       max_regression_ms=max(0, max(-r['gross_ms'] for r in pairs)),
                       gross_total_ms=fsum(r['gross_ms'] for r in pairs),
                       gross_avg_ms=mean(r['gross_ms'] for r in pairs),
                       gross_pct=100*fsum(r['gross_ms'] for r in pairs)/fsum(r['base_ms'] for r in pairs),
                       injected_total_ms=fsum(r['injected_ms'] for r in pairs),
                       injected_slower=sum(r['injected_ms'] < -1e-9 for r in pairs))
        for side, name in [('base', baseline), ('test', policy)]:
            values = sorted(r[side+'_ms'] for r in pairs)
            summary[side+'_mean_ms'] = mean(values)
            summary[side+'_p95_ms'] = values[ceil(0.95*n)-1]
            summary[side+'_queued'] = sum(r[side+'_wait'] > 0 for r in pairs)
            summary[side+'_chooser_ms'] = mean(t/1e6 for f in frames for _, t in f[arm][name]['timing'])
        yield summary, cases


def summarize(z, factor):
    def frames(name):
        data = json.loads(z.read(f'{factor:02d}/{name}.json'))
        if data['ssd_factor'] != factor:
            raise ValueError('mismatched cost')
        return data['frames']
    pilot, confirmation = frames('pilot'), frames('confirmation')
    both = pilot + confirmation
    yield from collect(factor, 'common', both)
    yield from collect(factor, 'pilot', pilot)
    yield from collect(factor, 'confirmation', confirmation)
    for scope in ('accepted_short_suffix', 'accepted_extrapolated_suffix'):
        yield from collect(factor, scope, [f for f in both if f['scope'] == scope])
    for name in ('subagents', 'subagents-followers', 'subagents-resident-peer', 'subagents-all-gaps'):
        subset = frames(name)
        yield from collect(factor, name, subset)
        yield from collect(factor, name+'-serial', subset, 'serial_control')
        if name == 'subagents':
            yield from collect(factor, name+'-calibrated', subset, 'calibrated_target')
        if name == 'subagents-all-gaps':
            for split, pilot in [('pilot', True), ('confirmation', False)]:
                yield from collect(factor, name+'-'+split, [f for f in subset if (f['row'] < 6) == pilot])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    summaries, changes = [], []
    with ZipFile(args.archive) as z:
        for factor in range(1, 17):
            for summary, cases in summarize(z, factor):
                summaries.append(summary)
                # Do not duplicate cases when reporting overlapping breakdowns.
                if summary['group'] in ('common', 'subagents', 'subagents-calibrated',
                                         'subagents-followers', 'subagents-resident-peer', 'subagents-all-gaps'):
                    changes.extend(cases)
    for label, rows in [('summary', summaries), ('cases', changes)]:
        with args.archive.with_suffix('.'+label+'.csv').open('w', encoding='utf-8', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
