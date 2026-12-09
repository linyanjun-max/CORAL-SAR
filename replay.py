"""CPU-only replay of the frozen exports distributed with CORAL-SAR."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import zipfile

import apmetrics
import coral
import gulf_metrics
import metrics

HERE = Path(__file__).resolve().parent
POLICIES = ('protected', 'K2', 'crop_geometry', 'pool', 'geometry')
CONTRAST = dict(geometry_per_crop=(-1,1,0,0),geometry_pooled=(0,0,-1,1),geometry_vs_K2=(-1,0,0,1),sharing_score=(-1,0,1,0),sharing_geometry=(0,-1,0,1),interaction=(1,-1,-1,1))
ARMS = ('K2','crop_geometry','pool','geometry')

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def encode(value): return (json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def close(actual, expected, label):
    if isinstance(expected,dict):
        for k, v in expected.items():
            if k not in actual: raise ValueError(label+': missing '+k)
            close(actual[k],v,label+'/'+k)
    elif isinstance(expected,list):
        if not isinstance(actual,list) or len(actual)!=len(expected):
            raise ValueError(label+': list length/type differs')
        for i,(a,b) in enumerate(zip(actual,expected)):close(a,b,f'{label}/{i}')
    elif isinstance(expected,(int,float)):
        if not math.isclose(actual,expected,rel_tol=1e-10,abs_tol=1e-10):
            raise ValueError(f'{label}: {actual} != {expected}')
    elif actual != expected:
        raise ValueError(label+': unequal value')

def check_archives():
    provenance=read(HERE/'provenance.json')
    for item in provenance['packages']:
        if Path(item['file']).name != item['file']:
            raise ValueError('Archive must be a filename')
        if sha(HERE/item['file']) != item['sha256']:
            raise ValueError('Archive SHA mismatch: '+item['file'])
    return provenance['packages']

def load_pack(name):
    with zipfile.ZipFile(HERE/name) as z:
        if z.namelist()!=['pack.json']: raise ValueError('Unexpected archive layout')
        raw=z.read('pack.json')
        item=next(x for x in read(HERE/'provenance.json')['packages'] if x['file']==name)
        if hashlib.sha256(raw).hexdigest()!=item['uncompressed_sha256']:
            raise ValueError('Uncompressed export hash mismatch: '+name)
        return json.loads(raw)

def evaluation_rows(rows, tau):
    values={}
    for r in rows:
        scores,boxes,truth=(r[k] for k in ('scores','boxes','truth'))
        high=[j for j,q in enumerate(scores) if q>=tau]
        low=sorted((j for j,q in enumerate(scores) if q<tau and high),key=lambda j:(-scores[j],j))
        masks=[sum((coral.iou(b,t)>=.5)<<k for k,t in enumerate(truth)) for b in boxes]
        values[r['image_index']]=(scores,boxes,truth,high,low,masks)
    return values

def simple_count(rows,selection):
    strict=fp=boxes=alarmed=0
    for r in rows:
        chosen=selection[r['image_index']]
        boxes+=len(chosen); alarmed+=bool(chosen); fp+=bool(chosen) and not r['truth']
        strict+=sum(any(coral.iou(r['boxes'][j],t)>=.5 for j in chosen) for t in r['truth'])
    return dict(strict=strict,image_fp=fp,boxes=boxes,alarmed=alarmed)

def run_record(record,request,with_metrics=True):
    tau=record['thresholds'][request]; rows=record['rows']; expected=record.get('expected',{}).get(request,{})
    selections={}; ledgers={}; scores={}; masks={}
    refs={r['image_index']:r for r in rows}
    material=evaluation_rows(rows,tau)
    for policy in POLICIES:
        selected,ledger=coral.allocate(rows,tau,policy)
        selections[policy]=selected;ledgers[policy]=ledger
        if record['cohort']=='gulf':
            targets={r['image_index']:r['targets'] for r in rows}
            predictions={r['image_index']:r for r in rows}
            scores[policy],_,_,_,_=gulf_metrics.evaluate(rows,predictions,targets,selected)
            key={'protected':'D_ONLY','pool':'SOURCE_GROUP_Q'}.get(policy,policy)
            close(scores[policy],expected['metrics'][key],record['key']+'/'+policy)
            if {str(k):v for k,v in selected.items()}!=expected['selected'][key]:
                raise ValueError('Native selection ledger differs: '+record['key']+'/'+policy)
        elif with_metrics:
            scores[policy],masks[policy]=metrics.evaluate(vars(apmetrics),material,selected,refs,False)
            for k in metrics.AP:
                if math.isnan(scores[policy][k]): scores[policy][k]=0.
            if 'metrics' in expected and policy in expected['metrics']:
                close(scores[policy],expected['metrics'][policy],record['key']+'/'+request+'/'+policy)
            elif record['cohort']=='historical_external' and policy=='protected':
                m=scores[policy]
                close(dict(strict=m['strict'],xml=m['targets'],false_alarms=m['image_fp'],negative_crops=m['negative_crops'],boxes=m['boxes'],AP50=m['AP50'],AP50_95=m['AP50_95']),expected,record['key'])
        else:
            scores[policy]=simple_count(rows,selected)
    if record['cohort']!='gulf':
        if len({scores[a]['boxes'] for a in ARMS})!=1:
            raise ValueError('Realized quota changed')
        if len({scores[a]['image_fp'] for a in POLICIES})!=1:
            raise ValueError('Alarm count changed')
    components={}
    if record['cohort']=='acquisition_disjoint' and with_metrics:
        units=defaultdict(list)
        for r in rows: units[r['acquisition_component']].append(r['image_index'])
        for component,ids in sorted(units.items()):
            strict=[sum(masks[a][i].bit_count() for i in ids) for a in ARMS]
            components[component]=dict(neg=sum(not material[i][2] for i in ids),fp=sum(not material[i][2] and bool(material[i][3]) for i in ids),xml=sum(len(material[i][2]) for i in ids),contrast={c:sum(v*w for v,w in zip(strict,weights)) for c,weights in CONTRAST.items()})
        close(components,expected['components'],record['key']+'/components')
    return dict(key=record['key'],cohort=record['cohort'],seed=record.get('seed'),model=record['model'],fold=record['fold'],request=request,metrics=scores,components=components),dict(key=record['key'],request=request,tau=tau,selected=selections,groups=ledgers)

def crossed(results,key):
    """Archived 20,000-draw crossed seed/component bootstrap."""
    import numpy as np
    seeds=sorted(results);rng=np.random.default_rng(20261114);reps=20000
    draw=rng.integers(len(seeds),size=(reps,len(seeds)))
    names=('neg','fp','xml',*CONTRAST)
    totals={k:np.zeros((len(seeds),reps),dtype=int) for k in names}
    for fold in range(4):
        records=[results[s][key][fold]['components'] for s in seeds];ids=sorted(records[0])
        assert all(sorted(r)==ids for r in records)
        samples=rng.integers(len(ids),size=(reps,len(ids)))
        for j,r in enumerate(records):
            for k in names:
                vals=[r[i][k] if k in ('neg','fp','xml') else r[i]['contrast'][k] for i in ids]
                totals[k][j]+=np.asarray(vals)[samples].sum(axis=1)
    picked={k:v[draw,np.arange(reps)[:,None]] for k,v in totals.items()}
    def ci(v):return np.percentile(v.mean(axis=1),[2.5,97.5]).tolist()
    return dict(fpr_percent=ci(100*picked['fp']/picked['neg']),strict={k:dict(count=ci(picked[k]),percentage_points=ci(100*picked[k]/picked['xml'])) for k in CONTRAST})

def selftest():
    rows=[dict(image_index=1,product='A;B.SAFE',boxes=[[0,0,10,10],[0,0,10,10],[20,20,30,30],[40,40,50,50]],scores=[.9,.8,.7,.6]),dict(image_index=2,product='B',boxes=[[0,0,10,10]],scores=[.1])]
    chosen,ledger=coral.allocate(rows,.85)
    assert chosen=={1:[0,2,3],2:[]} and sum(g['budget'] for g in ledger)==2
    assert len(coral.source_groups(rows))==1
    duplicate=[dict(r,boxes=[[0,0,10,10] for b in r['boxes']]) for r in rows]
    assert coral.allocate(duplicate,.85)[0]=={1:[0,1,2],2:[]}
    assert coral.allocate(rows,.95)[0]=={1:[],2:[]}
    assert 'torch' not in sys.modules
    print('SelfTest passed: provenance links, closed gates, overlap updates, zero-priority ties and exact quota.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['PlanOnly','SelfTest','Run','Verify'],default='PlanOnly')
    p.add_argument('--archives',nargs='*',help='Optional archive filenames; all are used by default')
    p.add_argument('--output',type=Path,default=HERE/'replay_output')
    args=p.parse_args()
    if args.stage=='SelfTest':selftest();return
    packages=check_archives()
    names=args.archives or [r['file'] for r in packages]
    assert set(names)<={r['file'] for r in packages}
    if args.stage=='PlanOnly':
        print(json.dumps(dict(archives=names,archive_bytes=sum(r['bytes'] for r in packages if r['file'] in names),training=False,model_forward=False,image_pixels=False),indent=2));return
    summaries=[]; primary={}; archive_summary=None
    args.output.mkdir(parents=True,exist_ok=True)
    for name in names:
        print('Replaying '+name,flush=True);pack=load_pack(name);ledger=[]
        for record in pack['records']:
            for request in record['thresholds']:
                summary,entry=run_record(record,request)
                summaries.append(summary);ledger.append(entry)
                if record['cohort']=='acquisition_disjoint':
                    primary.setdefault(record['seed'],{}).setdefault(request,[]).append(summary)
                    archive_summary=pack['archived']['summary']
        payload=gzip.compress(encode(ledger),mtime=0)
        out=args.output/(Path(name).stem+'_ledgers.json.gz')
        if args.stage=='Verify':
            close(json.loads(gzip.decompress(out.read_bytes())),ledger,'Saved allocation ledger '+name)
        elif out.exists():
            close(json.loads(gzip.decompress(out.read_bytes())),ledger,'Existing allocation ledger '+name)
        else:out.write_bytes(payload)
    primary_summary={}
    if len(primary)==6:
        for request in ('0.01','0.05'):
            for values in primary.values(): values[request].sort(key=lambda r:r['fold'])
            combined={s:{a:metrics.combine([r['metrics'][a] for r in value[request]]) for a in POLICIES} for s,value in primary.items()}
            values={a:{k:statistics.mean(v[a][k] for v in combined.values()) for k in next(iter(combined.values()))[a]} for a in POLICIES}
            contrasts={c:statistics.mean(sum(v[a]['strict']*w for a,w in zip(ARMS,weights)) for v in combined.values()) for c,weights in CONTRAST.items()}
            bootstrap=crossed(primary,request)
            expected=archive_summary['requests'][request]
            close(values,expected['metrics'],'primary mean metrics')
            close(contrasts,expected['contrasts'],'primary mean contrasts')
            close(bootstrap,expected['crossed_95'],'primary crossed intervals')
            primary_summary[request]=dict(metrics=values,contrasts=contrasts,crossed_95=bootstrap)
    result=dict(records=summaries,primary=primary_summary,archives=names,checks=dict(native_candidates=True,protected_boxes=True,alarms=True,realized_quota=True,archived_metrics=True),training=False,model_forward=False)
    output=args.output/'results.json'
    if args.stage=='Verify':close(read(output),json.loads(encode(result)),'Saved replay')
    elif output.exists() and output.read_bytes()!=encode(result):raise ValueError('Use a new output directory')
    else:output.write_bytes(encode(result))
    if 'torch' in sys.modules:raise ValueError('Model runtime imported')
    files={p.name:sha(p) for p in args.output.iterdir() if p.is_file() and (p.name=='results.json' or p.name.endswith('_ledgers.json.gz'))}
    receipt=dict(stage=args.stage,archives=names,fold_request_records=len(summaries),files=files,archived_metric_anchors=True,primary_six_seed_and_bootstrap_verified=len(primary)==6,training=False,model_forward=False,image_pixels=False)
    if args.stage=='Verify':
        (args.output/'verification.json').write_bytes(encode(receipt))
    else:
        (args.output/'run_completion.json').write_bytes(encode(receipt))
    print(f'{args.stage} complete: {len(summaries)} fold/request records; archived metric anchors passed.',flush=True)

if __name__=='__main__':main()
