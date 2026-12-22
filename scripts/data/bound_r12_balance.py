"""R12-ANA-04: certify a pooled offline headroom interval for the frozen grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from fractions import Fraction as F
import json
from pathlib import Path
from zipfile import ZipFile

from restore_edge_select.offline_bounds import search
from scripts.data.study_r12_balance import inputs, make, GRID, bl

E = Path('docs/evidence')


def solve(job):
    index, meta, trace, data, budget = job
    name, source, offset = meta[:3]
    weka = name == 'weka'
    rows = []
    for (g, k), d in zip(GRID, data, strict=True):
        assert (g,k) == (d['g'],d['k']) and d['test']=='grid'
        ex = make(trace, weka, 'grid', g, k)
        runs = []
        for j in (1,2,0):
            r = ex.run('fixed', boundaries=[row['actions'][j] for row in d['rows']])
            assert all(float(t-a)==row['ms'][j] for t,a,row in zip(r['completion_ms'],ex.arrivals,d['rows'],strict=True))
            runs.append(r)
        loc, ent, _ = [r['response_sum_ms'] for r in runs]
        lo,hi,plan,nodes=search(ex,runs,256 if weka else budget,resource_floor=True,dominance=True)
        assert 0<=lo<=hi<=min(loc,ent)
        if hi < min(r['response_sum_ms'] for r in runs):
            assert ex.run('fixed',boundaries=plan)['response_sum_ms']==hi
        if d['offline'] is not None:
            assert lo==hi and float(loc-lo)==d['offline'][1] and float(ent-lo)==d['offline'][2]
        rows.append(dict(dataset=name, g=float(g), k=float(k), source=source, offset=offset,
                         n=len(ex.arrivals), nodes=nodes, exact=int(lo==hi), checked=int(d['offline'] is not None),
                         local_ms=loc, entry_ms=ent, opt_lo=lo, opt_hi=hi))
    return index, rows


def jobs(budget):
    with ZipFile(E/'r12-balance.zip') as z:
        for f,h in json.loads(z.read('inputs.json'))['hashes'].items():
            assert bl.sha256(Path(f))==h,f
        for i,(meta,tr) in enumerate(inputs()):
            data=json.loads(z.read(f'frames/{i:03}.json'))
            assert list(meta)==data['meta']
            yield i,meta,tr,[x for x in data['data'] if x['test']=='grid'],budget


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--nodes',type=int,default=192)
    args=p.parse_args()
    work=list(jobs(args.nodes))
    assert len(work)==183
    work.sort(key=lambda t:t[1][0]=='weka')
    out=Path('outputs/r12')/f'bounds-{args.nodes}'
    out.mkdir(parents=True,exist_ok=True)
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(args.workers) as pool:
        for f in as_completed([pool.submit(solve,j) for j in work]):
            i,rows=f.result()
            with (out/f'{i:03}.csv').open('w',newline='') as stream:
                w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            if i>=171 or i%20==0:
                print(i, sum(r['exact'] for r in rows),sum(r['nodes'] for r in rows),flush=True)
    summarize(out)


def summarize(out):
    grouped = {}
    for index in range(183):
        with (out/f'{index:03}.csv').open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows)==30
        for row in rows:
            key = row['dataset'], float(row['g']), float(row['k'])
            grouped.setdefault(key, []).append(row)
    with (E/'r12-balance.summary.csv').open() as f:
        archived={(r['dataset'],float(r['g']),float(r['k'])):r for r in csv.DictReader(f) if r['test']=='grid'}
    assert len(grouped)==90 and grouped.keys()==archived.keys()
    results=[]
    for (ds,g,k), rows in sorted(grouped.items()):
        ref=archived[ds,g,k]
        assert len({(r['source'],r['offset']) for r in rows})==len(rows)
        stats={c:sum(int(r[c]) for r in rows) for c in ('n','nodes','exact','checked')}
        n=stats['n']
        assert int(ref['total'])==n
        values={c:sum(F(r[c]) for r in rows) for c in ('local_ms','entry_ms','opt_lo','opt_hi')}
        for c in ('local','entry'):
            assert abs(float(values[c+'_ms']/n)-float(ref[c+'_avg']))<1e-7
        gain=values['local_ms']-values['entry_ms']
        minimum=values['local_ms']-values['opt_hi']
        maximum=values['local_ms']-values['opt_lo']
        assert 0<=gain<=minimum<=maximum
        results.append(dict(dataset=ds,g=g,k=k,windows=len(rows),**stats,**values,gain=gain,
                            space_min=minimum,space_max=maximum))
    assert sum(r['checked'] for r in results)==7 and sum(r['n'] for r in results)==47700
    assert sum(r['gain']>0 for r in results)==23
    with (E/'r12-balance.bounds.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n');w.writeheader()
        for row in results:
            w.writerow({k:float(v) if isinstance(v,F) else v for k,v in row.items()})
    for label in ('bailian','hold','weka','all','equal'):
        part=[r for r in results if label in ('all','equal',r['dataset'])]
        denom=sum(1 if label=='equal' else r['n'] for r in part)
        gain,low,high=[sum(r[key]/(r['n'] if label=='equal' else 1) for r in part)/denom
                       for key in ('gain','space_min','space_max')]
        print(label,'exact',sum(r['exact'] for r in part),'/',sum(r['windows'] for r in part),
              'complete groups',sum(r['exact']==r['windows'] for r in part),
              'mean gain, min/max room, capture% lo/hi:',*[float(v) for v in (gain,low,high,100*gain/high,100*gain/low)])


if __name__=='__main__':
    main()
