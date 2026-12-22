"""Convert archived SSD settings, check matched 512-token points and probe two individual pairs."""
import argparse
import csv
from fractions import Fraction as F
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from scripts.data.study_r12_equal_cost import (B, W, BAILIAN, WEKA, E, TRACE_DIR, MODEL,
                                             bailian_out, bl, check, weka_window, wk)


def probe(name, ref, make, i, shallow, deep, factors):
    exp = make(F(1))
    delta = exp.recompute(i, shallow) - exp.recompute(i, deep)
    if delta <= 0:
        raise ValueError('paired compute saving must be positive')
    levels = [('original', F(k)) for k in factors] + [('equal512', ref[1]/ref[0])]
    levels += [('paired', delta*F(k, 100)/ref[0]) for k in (99, 100, 101)]
    for tag, factor in levels:
        exp = make(factor)
        ssd = ref[0]*factor
        check(exp, ssd)
        def costs(c):
            deps = exp.candidates[i][c]
            extra = set(deps)-exp.initial
            copy = (exp.path_time('device_copy', exp.objects[deps[-1]]['bytes'])
                    if 0 < c < exp.lengths[i] and deps[-1] in exp.initial else F(0))
            return [sum((exp.transfer_time(o) for o in extra if exp.objects[o]['tier'] == tier), F(0))
                    for tier in ('SSD','RAM')] + [copy]
        ds, ram, copy = [b-a for a,b in zip(costs(shallow), costs(deep), strict=True)]
        assert ds == ssd
        if name == 'bailian':
            out = bailian_out(exp)
            ahead = out['entry']
        else:
            out = wk.common.replay(exp.trace, MODEL)
            ahead = out['entry-replay']
        base = out['local-cost']
        a, b = base['boundaries'][i], ahead['boundaries'][i]
        assert a == (deep if ssd + ram + copy <= delta else shallow)
        fixed = list(base['boundaries'])
        fixed[i] = b
        alt = exp.run('fixed', boundaries=fixed)
        base_fixed = exp.run('fixed', boundaries=base['boundaries'])
        gain = [float(x-y) for x,y in zip(base_fixed['completion_ms'],alt['completion_ms'],strict=True)]
        yield dict(dataset=name, kind=tag, old_scale=float(factor), ref_ratio=float(ssd/ref[1]),
                   pair_ratio=float(ssd/delta), ssd_ms=float(ssd), extra_ram_ms=float(ram),
                   saved_copy_ms=float(-copy), saved_compute_ms=float(delta),
                   local_break_even_ssd_ms=float(delta-ram-copy), local=a, entry=b,
                   local_wait_ms=base['queue_wait_ms'][i], entry_wait_ms=ahead['queue_wait_ms'][i],
                   local_response_ms=base['response_ms'][i], entry_response_ms=ahead['response_ms'][i],
                   isolated_avg_ms=mean(gain), isolated_max_regression_ms=max(0,-min(gain)))


def pair_rows():
    fixture = bl.read(bl.FIXTURE)
    data = next(bl.window_data(TRACE_DIR,bl.TRACES[1],[107],fixture,MODEL,[('ssd',F(1))]))[-1]
    def build(scale):
        return bl.make_experiment(fixture,MODEL,data,'ssd',scale,128)
    i, = [j for j,r in enumerate(build(F(1)).requests) if r['id']=='263']
    yield from probe('bailian', B, build, i, 0, 512, (1, 10, 11, 12))
    with ZipFile(WEKA) as z:
        pilot = json.loads(z.read('04/pilot.json'))
    trace, = [r['trace'] for r in pilot['source_manifest'] if r['source']=='062126-row-4.json']
    frame, = [r for r in pilot['frames'] if r['trace']==trace and r['offset']==396]
    yield from probe('weka', W, lambda scale: weka_window(frame,scale), 2, 768, 896, (1, 4, 11, 12))


def calibrated_rows():
    """Use exactly R11's difference of per-depth GPU medians, not median of differences."""
    with ZipFile(WEKA) as z:
        ref = json.loads(z.read('01/subagents.json'))
    with ZipFile(wk.ARCHIVE) as z:
        assert bl.sha256(wk.CAL) == json.loads(z.read('r11-weka-subagents.json'))['calibration_sha256']
    times = {(g['receipt']['boundary'] + g['receipt']['tail'], int(depth)): F(value)
             for g in wk.common.read(wk.CAL)['groups']['trajectory']
             for depth, value in g['prefill_median_ms_by_depth'].items()}
    for frame in ref['frames']:
        source, = [s for s in ref['source_manifest'] if s['row'] == frame['row']]
        path = Path('data/raw/weka') / source['file']
        assert bl.sha256(path) == source['sha256']
        root = wk.common.read(path)['rows'][0]['row']
        rows = sorted((r for r,_ in wk.branches.tree_rows(root)),key=lambda r:r['t'])
        prefixes = wk.common.terminal(rows)
        ends = [wk.branches.completed(row) for row in rows]
        target = frame['requests'][-1]
        a, b = target['absolute_candidates']
        delta = times[target['input_tokens'], a] - times[target['input_tokens'], b]
        levels = [('original', F(k)) for k in range(1,17)] + [('equal512', W[1]/W[0])]
        levels += [('paired', delta*F(k,100)/W[0]) for k in (99,100,101)]
        for kind, factor in levels:
            episode, _ = wk.branches.case(rows,prefixes,ends,min(frame['peer_indices']),frame['index'],
                                          MODEL,wk.scaled(factor),deepest_peer=False,followers=False,short_only=True)
            trace, mapping, _, _ = episode
            assert mapping == frame['requests']
            check(wk.common.ReferenceTailExperiment(trace, MODEL), factor*W[0])
            result = wk.branches.calibrated_replay(trace, MODEL, mapping, times)
            if kind == 'original':
                with ZipFile(WEKA) as z:
                    old, = [f['calibrated_target'] for f in json.loads(z.read(f'{int(factor):02}/subagents.json'))['frames']
                            if f['index']==frame['index']]
                for policy in wk.common.POLICIES:
                    for field in ('boundaries','response_ms','queue_wait_ms'):
                        assert result[policy][field] == old[policy][field]
            local, ahead = (result[k] for k in ('local-cost', 'entry-replay'))
            yield dict(target=frame['index'],kind=kind,old_scale=float(factor),ref_ratio=float(factor*W[0]/W[1]),
                       pair_ratio=float(factor*W[0]/delta),ssd_ms=float(factor*W[0]),saved_compute_ms=float(delta),
                       local=a+local['boundaries'][-1],entry=a+ahead['boundaries'][-1],
                       target_saving_ms=local['response_ms'][-1]-ahead['response_ms'][-1])


def curves(equal):
    with BAILIAN.open(encoding='utf-8') as f:
        old_b = [r for r in csv.DictReader(f) if r['run']=='local-cost-holdout-105' and r['policy']=='entry']
    with WEKA.with_suffix('.summary.csv').open(encoding='utf-8') as f:
        old_w = [r for r in csv.DictReader(f) if r['group']=='common' and r['policy']=='entry-replay']
    for name, ref, rows in [('bailian', B, old_b), ('weka', W, old_w)]:
        for r in rows + [equal[name]['summary']]:
            new = r is equal[name]['summary']
            k = ref[1]/ref[0] if new else F(r.get('io_scale', r.get('factor')))
            if new:
                assert F(equal[name]['ssd_ms']) == ref[1]
            yield dict(dataset=name, kind='equal512' if new else 'original', old_scale=float(k),
                       ssd_ms=float(k*ref[0]), compute512_ms=float(ref[1]), ref_ratio=float(k*ref[0]/ref[1]),
                       requests=int(r.get('simulated_requests',r.get('requests'))),
                       changes=int(r.get('boundary_changes',r.get('changes'))),
                       slower=int(r.get('requests_slower',r.get('slower'))),
                       gross_avg_ms=float(r.get('mean_gain_ms',r.get('gross_avg_ms'))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as z:
        for p, h in json.loads(z.read('inputs.json')).items():
            if bl.sha256(Path(p)) != h:
                raise ValueError(f'input changed: {p}')
        equal = {k: json.loads(z.read(k+'.json')) for k in ('bailian','weka')}
    audit = bl.read(WEKA.with_suffix('.audit.json')) + equal['weka']['audit']
    print('Changed windows / still different in serial / optimal:',len(audit),
          sum(f['serial_local']!=f['serial_entry'] for f in audit), sum(f['entry_gap_ms']==0 for f in audit))
    rows = sorted(curves(equal),key=lambda r:(r['dataset'],r['ref_ratio']))
    probes = list(pair_rows())
    assert len(rows)==26 and len(probes)==16
    for kind, data in [('curve',rows),('pairs',probes),('gpu',list(calibrated_rows()))]:
        with args.archive.with_suffix('.'+kind+'.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f, fieldnames=data[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)


if __name__ == '__main__':
    main()
