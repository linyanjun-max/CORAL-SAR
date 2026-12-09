"""Archived metric functions; source and hash are recorded in provenance.json."""
import math
from collections import defaultdict
from statistics import mean
import numpy as np
AP=("AP50","AP75","AP50_95","filtered_AP50")

def need(condition, message):
    if not condition:
        raise ValueError(message)

def intersect(a, b):
    rect = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return rect if rect[0] < rect[2] and rect[1] < rect[3] else None

def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])

def union(rects, verify=False):
    if not rects:
        return 0.
    if verify:
        # Independent coordinate subdivision.
        xs = sorted({x for r in rects for x in (r[0], r[2])})
        ys = sorted({y for r in rects for y in (r[1], r[3])})
        xi = {x:i for i,x in enumerate(xs)}
        yi = {y:i for i,y in enumerate(ys)}
        counts = np.zeros((len(xs),len(ys)),dtype=np.int32)
        for x0,y0,x1,y1 in rects:
            a,b,c,d = xi[x0],yi[y0],xi[x1],yi[y1]
            counts[a,b] += 1
            counts[c,d] += 1
            counts[a,d] -= 1
            counts[c,b] -= 1
        covered = counts.cumsum(0).cumsum(1)[:-1,:-1] > 0
        return float(np.outer(np.diff(xs),np.diff(ys))[covered].sum())
    xs = sorted({x for r in rects for x in (r[0], r[2])})
    strips = []
    for x0,x1 in zip(xs,xs[1:]):
        intervals = sorted((r[1],r[3]) for r in rects if r[0]<x1 and r[2]>x0)
        end = -math.inf
        length = 0.
        for y0,y1 in intervals:
            length += max(0.,y1-max(y0,end))
            end = max(y1,end)
        strips.append((x1-x0)*length)
    return math.fsum(strips)

def evaluate(ap, rows, sel, refs, verify):
    report = defaultdict(float)
    hits, samples = {}, []
    for i,row in sorted(rows.items()):
        scores, boxes, truth, _, _, masks = row
        chosen = sel[i]
        pred = [{"box":boxes[j], "score":scores[j]} for j in chosen]
        samples.append(dict(image=i, oil=bool(truth), truth=truth, pred=pred))
        strict = 0
        for j in chosen:
            strict |= masks[j]
        hits[i] = strict
        report["strict"] += strict.bit_count()
        report["targets"] += len(truth)
        report["boxes"] += len(chosen)
        report["alarmed"] += bool(chosen)
        width,height = refs[i]["width"],refs[i]["height"]
        clipped = [b for j in chosen if (b:=intersect(boxes[j],(0,0,width,height)))]
        extent = union(clipped,verify)/(width*height)
        cells = set()
        for x0,y0,x1,y1 in clipped:
            x0,y0 = max(0.,x0-16),max(0.,y0-16)
            x1,y1 = min(width,x1+16),min(height,y1+16)
            cells.update((x,y) for x in range(int(x0//512),math.ceil(x1/512))
                         for y in range(int(y0//512),math.ceil(y1/512)))
        report["windows"] += len(cells)
        if truth:
            report["oil_crops"] += 1
            report["oil_area_sum"] += extent
            weak = np.zeros(len(truth),dtype=bool)
            for p in pred:
                flags = ap["contact"](p["box"],truth)
                weak |= flags
                report["unknown"] += not flags.any()
            report["weak"] += int(weak.sum())
            for target in truth:
                need(area(target)>0,"Invalid XML rectangle")
                parts = [b for box in clipped if (b:=intersect(box,target))]
                report["xml_area_sum"] += union(parts,verify)/area(target)
        else:
            report["negative_crops"] += 1
            report["image_fp"] += bool(chosen)
            report["negative_boxes"] += len(chosen)
            report["negative_area_sum"] += extent
    standard = ap["official_slow" if verify else "official"](samples)
    report.update({k:standard[k] for k in AP[:3]})
    report["filtered_AP50"] = ap["support"](samples)["AP50"]
    return dict(report), hits

def combine(folds):
    keys = set().union(*(f.keys() for f in folds))
    values = {k:mean(f[k] for f in folds) if k in AP else sum(f.get(k,0) for f in folds)
              for k in sorted(keys)}
    values["strict_percent"] = 100*values["strict"]/values["targets"]
    values["weak_percent"] = 100*values["weak"]/values["targets"]
    for a,n in (("oil","oil_crops"),("negative","negative_crops"),("xml","targets")):
        values[f"{a}_area_percent"] = 100*values[f"{a}_area_sum"]/values[n]
    return values
