"""R12-CPU-02: SSD transfer time in units of a 512-token prefill or a paired compute delta."""
import argparse
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile, ZIP_DEFLATED

from restore_edge_select.prefill_cost import build_prefill_cost
from scripts.cpu.dynamic import dynamic_cpu_inputs as bl
from scripts.cpu.replay.study_boundary_factors import predict
from scripts.cpu.replay.study_bailian import p95
from scripts.data import study_r12_weka_ssd as wk
from scripts.data.audit_r12_weka_ssd import load_rows
from scripts.data.summarize_r12_weka_ssd import collect

E = Path('docs/evidence')
WEKA = E / 'r12-weka-ssd.zip'
BAILIAN = E / 'local-cost-holdout-summary.csv'
MODEL = bl.read(bl.MODEL)['models'][0]
BYTES = MODEL['payload']['checkpoint_bytes']
TRACE_DIR = Path('data/raw/bailian')


def reference(cost):
    ssd = cost['ssd_to_device']
    transfer = F(ssd['startup_ms']) + BYTES / F(ssd['bytes_per_ms'])
    compute = build_prefill_cost(cost['recompute'], MODEL)(0, 512)
    return transfer, compute


B = reference(dict(bl.read(bl.IO)['cost'], recompute=bl.read(bl.GRID)))
W = reference(wk.scaled(1))


def check(exp, expected):
    if exp.path_time('ssd_to_device', BYTES) != expected:
        raise ValueError('inexact SSD calibration')


def bailian_out(exp):
    out = {}
    for key in ('local-cost', 'entry'):
        mode, opts = ('local-cost', {}) if key == 'local-cost' else ('snapshot-screened', dict(
            score_candidate=lambda row: predict('fifo_snapshot', row), screen_mode='unsettled',
            queue_horizon=4, screen_search='entry'))
        run = exp.run(mode, profile_decisions=True, **opts)
        paid = exp.run(mode, inject_measured=True, **opts)
        def times(result):
            return [float(t-a) for t, a in zip(result['completion_ms'], exp.arrivals, strict=True)]
        out[key] = dict(boundaries=run['boundaries_tokens'], response_ms=times(run),
                        injected_ms=times(paid), timing=run['decision_profile_ns'],
                        queue_wait_ms=list(map(float, run['queue_wait_ms'])))
    return out


def bailian_cases():
    fixture = bl.read(bl.FIXTURE)
    layouts = list(product(('split', 'ram', 'ssd'), (F(1), F(1, 4))))
    for name in bl.TRACES:
        for win, placement, spacing, data in bl.window_data(TRACE_DIR, name, range(105, 108), fixture, MODEL, layouts):
            for budget in (128, 384):
                exp = bl.make_experiment(fixture, MODEL, data, 'ssd', B[1]/B[0], budget)
                check(exp, B[1])
                yield dict(trace=name, window=win, placement=placement, spacing=str(spacing), budget=budget,
                           ids=[r['id'] for r in exp.requests], out=bailian_out(exp))


def bailian_stats(frames):
    metrics = []
    for frame in frames:
        a, b = [frame['out'][k] for k in ('local-cost', 'entry')]
        x, y = a['response_ms'], b['response_ms']
        delta = [i-j for i, j in zip(x, y, strict=True)]
        metrics.append(dict(requests=len(x), changes=sum(i != j for i, j in zip(a['boundaries'], b['boundaries'], strict=True)),
                            gross_avg_ms=mean(delta), slower=sum(d < -1e-9 for d in delta),
                            base_mean_ms=mean(x), test_mean_ms=mean(y),
                            base_p95_ms=p95(x), test_p95_ms=p95(y),
                            base_chooser_ms=mean(ns for _, ns in a['timing'])/1e6,
                            test_chooser_ms=mean(ns for _, ns in b['timing'])/1e6,
                            injected_avg_ms=mean(a['injected_ms'])-mean(b['injected_ms']),
                            max_regression_ms=max(0, -min(delta))))
    how = {'requests': sum, 'changes': sum, 'slower': sum, 'max_regression_ms': max}
    return {k: how.get(k, mean)(m[k] for m in metrics) for k in metrics[0]}


def weka_cases():
    cost = wk.scaled(W[1]/W[0])
    if reference(cost)[0] != W[1]:
        raise ValueError('inexact Weka calibration')
    with ZipFile(wk.ARCHIVE) as z:
        for group in ('pilot', 'confirmation'):
            ref = json.loads(z.read('r11-weka-'+group+'.json'))
            result = wk.run(ref, MODEL, cost)
            wk.verify(ref, result, W[1]/W[0])
            yield from result['frames']


def weka_window(frame, scale):
    with ZipFile(WEKA) as z:
        group = frame['trace']
        manifests = [s for g in ('pilot', 'confirmation') for s in json.loads(z.read(f'01/{g}.json'))['source_manifest']]
    source, = [s for s in manifests if s['trace'] == group]
    rows = load_rows(source['source'], source['sha256'])
    i = frame['offset']
    view = rows[i-8:i+4]
    trace, _ = wk.common.make_case(view, wk.common.terminal(view), MODEL, wk.scaled(scale))
    return wk.common.ReferenceTailExperiment(trace, MODEL)


def serial_audit(frames):
    audit = []
    for f in frames:
        out = f['out']
        local, entry = [out[k]['boundaries'] for k in ('local-cost', 'entry-replay')]
        if local == entry:
            continue
        exp = weka_window(f, W[1]/W[0])
        check(exp, W[1])
        serial = wk.branches.serial_control(exp.trace, MODEL)
        fixed = exp.run('fixed', boundaries=entry)
        if [float(t-a) for t,a in zip(fixed['completion_ms'], exp.arrivals, strict=True)] != out['entry-replay']['response_ms']:
            raise ValueError('fixed replay drift')
        best = exp.offline()
        audit.append(dict(trace=f['trace'], offset=f['offset'], local=local, entry=entry,
                          serial_local=serial['local-cost']['boundaries'], serial_entry=serial['entry-replay']['boundaries'],
                          scope=f['scope'], enumerated=best['combinations_evaluated'], optimal=best['offline_optima'],
                          entry_gap_ms=float(fixed['response_sum_ms']-best['response_sum_ms'])))
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    bl.verify_traces(TRACE_DIR)
    with ZipFile(args.out, 'x', compression=ZIP_DEFLATED) as z:
        hashes = {str(p.relative_to(bl.ROOT)): bl.sha256(p) for p in (bl.GRID, bl.IO, bl.MODEL, bl.MANIFEST, bl.OVERLAP, bl.FIXTURE)}
        hashes.update({str(p): bl.sha256(p) for p in (wk.COST, wk.ARCHIVE, WEKA, BAILIAN)})
        z.writestr('inputs.json', json.dumps(hashes))
        for name, ref, cases in [('bailian', B, bailian_cases), ('weka', W, weka_cases)]:
            frames = list(cases())
            if name == 'bailian':
                stats = bailian_stats(frames)
                audit = []
            else:
                stats = list(collect('equal', 'common', frames))[1][0]
                audit = serial_audit(frames)
            assert (len(frames),stats['requests']) == ((108,7488) if name=='bailian' else (171,684))
            print(name, stats, audit, flush=True)
            z.writestr(name+'.json', json.dumps(dict(ssd_ms=str(ref[1]), base_scale=str(ref[1]/ref[0]),
                                                     summary=stats, audit=audit, frames=frames)))


if __name__ == '__main__':
    main()
