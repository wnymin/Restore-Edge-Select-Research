"""R12. Run from the research repository with PYTHONPATH=src."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from scripts.data import study_r11_weka as common, study_r11_subagents as branches

COST = Path('configs/r10-local-holdout-cost-v1.json')
SPEC = Path('configs/qwen3.5-4b.json')
ARCHIVE = Path('docs/evidence/r11-weka-replays.zip')
CAL = Path('docs/evidence/r11-resident-pair.json')


def scaled(factor):
    cost = common.read(COST)['cost']
    ssd = cost['ssd_to_device']
    ssd['bytes_per_ms'] = str(Fraction(ssd['bytes_per_ms']) / factor)
    ssd['startup_ms'] *= factor
    return cost


def run(ref, spec, cost):
    paths = [Path('data/raw/weka') / (s.get('file') or s['source']) for s in ref['source_manifest']]
    if 'deepest_peer_anchor' not in ref:
        return common.report(paths, spec, cost)
    calibration = None
    if 'calibrated_target' in ref:
        calibration = {(shape['receipt']['boundary'] + shape['receipt']['tail'], int(depth)): Fraction(value)
                       for shape in common.read(CAL)['groups']['trajectory']
                       for depth, value in shape['prefill_median_ms_by_depth'].items()}
    return branches.report(paths, spec, cost, deepest_peer=ref['deepest_peer_anchor'],
                           followers=ref['include_at_most_two_followers'],
                           short_only=ref['target_gap_limit_tokens'] is not None, calibration=calibration)


def verify(ref, actual, factor):
    for key in ['source_manifest', 'counts', 'observed_targets']:
        if actual.get(key) != ref.get(key):
            raise ValueError(f'R11 inputs changed: {key}')
    for a, b in zip(ref['frames'], actual['frames'], strict=True):
        for key in a:
            if key not in ('out', 'serial_control', 'calibrated_target'):
                if a[key] != b[key]:
                    raise ValueError(f'R11 window changed: {key}')
            elif factor == 1:
                for policy in common.POLICIES:
                    for field in ['boundaries', 'queue_wait_ms', 'response_ms']:
                        if a[key][policy][field] != b[key][policy][field]:
                            raise ValueError(f'R11 reproduction failed: {policy} {field}')


def sweep(factor):
    spec = common.read(SPEC)['models'][0]
    cost = scaled(factor)
    results = {}
    with ZipFile(ARCHIVE) as z:
        for filename in sorted(z.namelist()):
            ref = json.loads(z.read(filename))
            name = filename.removeprefix('r11-weka-').removesuffix('.json')
            # Normalize tuples (branch paths) to the archived JSON representation.
            result = json.loads(json.dumps(run(ref, spec, cost)))
            verify(ref, result, factor)
            frames = result['frames']
            data = {'ssd_factor': factor, 'ssd_to_device': cost['ssd_to_device'],
                    'source_manifest': result['source_manifest'], 'frames': frames}
            results[f'{factor:02d}/{name}.json'] = json.dumps(data, separators=(',', ':'))
            print(factor, name, [(v['action_changes'], round(v['gross_total_ms'], 3))
                                 for v in branches.compare(frames).values()], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    with ZipFile(args.out, 'x', compression=ZIP_DEFLATED) as z:
        z.writestr('inputs.json', json.dumps({str(p): sha256(p.read_bytes()).hexdigest()
                                             for p in (COST, SPEC, ARCHIVE, CAL)}))
        for name, data in sweep(1).items():
            z.writestr(name, data)
        with ProcessPoolExecutor(args.workers) as pool:
            for group in pool.map(sweep, range(2, 17)):
                for name, data in group.items():
                    z.writestr(name, data)


if __name__ == '__main__':
    main()
