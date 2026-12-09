"""AP forms for S141. All inputs are saved boxes+scores; no model, no pixel access.

Rows are dicts with keys: image, oil, truth (list of boxes), small (list of bool),
pred (list of dict(box=..., score=...)).

P1 `official`      : unmatched prediction is a false positive (DARTIS unknown==FP semantics).
P2 `support`       : predictions with no weak contact to any XML on an oil image are ignored.
P3 `support_event` : XML-event units; unknown ignored; one FP per alarmed no-oil image.

AP integration is the 101-point precision-envelope rule used by the project's E2 bridge,
so the full-pool R50 anchor can be reproduced exactly.
"""
import math

import numpy as np

THRESHOLDS = [round(0.5 + 0.05*j, 2) for j in range(10)]
GRID = np.arange(101)/100


def contact(box, truth):
    """Weak contact as frozen by the project: IoU>=0.1 or intersection/box_area>=0.5."""
    if not truth:
        return np.zeros(0, bool)
    a = np.asarray([box], float)
    b = np.asarray(truth, float).reshape(-1, 4)
    wh = np.maximum(0., np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]))
    inter = wh.prod(2)[0]
    aa = np.maximum(1., (a[:, 2]-a[:, 0])*(a[:, 3]-a[:, 1]))
    ba = np.maximum(1., (b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1]))
    iou = inter/np.maximum(1., aa[0]+ba-inter)
    return (iou >= 0.1) | (inter/aa[0] >= 0.5)


def iou_matrix(boxes, truth):
    if not boxes or not truth:
        return np.zeros((len(boxes), len(truth)))
    a = np.asarray(boxes, float).reshape(-1, 4)
    b = np.asarray(truth, float).reshape(-1, 4)
    wh = np.maximum(0., np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]))
    inter = wh.prod(2)
    aa = (a[:, 2]-a[:, 0])*(a[:, 3]-a[:, 1])
    ba = (b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1])
    return inter/np.maximum(1e-12, aa[:, None]+ba[None, :]-inter)


def _curve(recall, precision):
    """101-point precision envelope sampling, identical to the project's E2 bridge."""
    n = len(precision)
    if not n:
        return float('nan'), np.zeros(101)
    envelope = np.maximum.accumulate(np.asarray(precision, float)[::-1])[::-1]
    indices = np.searchsorted(np.asarray(recall, float), GRID, side='left')
    valid = indices < n
    sampled = np.zeros(101)
    sampled[valid] = envelope[indices[valid]]
    return float(sampled.mean()), sampled


def _integrate(tp_flags, count_gt):
    """tp_flags: 0/1 per ranked entry, 1 = one new ground-truth object matched."""
    cumulative = np.cumsum(tp_flags)
    n = len(tp_flags)
    if not n or not count_gt:
        return float('nan'), np.zeros(101)
    precision = cumulative/np.arange(1, n+1)
    recall = cumulative/count_gt
    return _curve(recall, precision)


def _match(rows, thresholds):
    """Greedy 1-1 matching per image, global score order, independent per IoU threshold."""
    ordered, matrices, used, gt_ids = [], {}, {}, {}
    count_gt = 0
    for row in rows:
        image = row['image']
        truth = row['truth']
        gt_ids[image] = list(range(len(truth)))
        matrices[image] = iou_matrix([p['box'] for p in row['pred']], truth)
        used[image] = np.zeros((len(thresholds), len(truth)), bool)
        count_gt += len(truth)
        ordered.extend((float(p['score']), image, j) for j, p in enumerate(row['pred']))
    ordered.sort(key=lambda r: (-r[0], r[1], r[2]))
    n = len(ordered)
    matched = np.full((len(thresholds), n), -1, np.int32)
    for k, (_, image, j) in enumerate(ordered):
        ious = matrices[image][j]
        if not len(ious):
            continue
        for t, threshold in enumerate(thresholds):
            available = np.where(used[image][t], -1., ious)
            best = int(np.argmax(available))
            if available[best] >= threshold:
                used[image][t, best] = True
                matched[t, k] = gt_ids[image][best]
    return matched, ordered, count_gt


def official(rows, thresholds=THRESHOLDS):
    """P1: every unmatched prediction is a false positive."""
    matched, ordered, count_gt = _match(rows, thresholds)
    tp = matched >= 0
    ap = []
    for t in range(len(thresholds)):
        value, _ = _integrate(tp[t].astype(float), count_gt)
        ap.append(value)
    recall = np.cumsum(tp, axis=1)/count_gt if count_gt else np.zeros_like(tp, float)
    return dict(images=len(rows), ground_truth=count_gt, predictions=len(ordered),
                AP50=ap[0], AP75=ap[5], AP50_95=sum(ap)/len(ap), AP_by_iou=ap,
                maximum_recall=[float(recall[t, -1]) for t in range(len(thresholds))] if len(ordered) else [0.]*len(thresholds),
                positives=int(tp[0].sum()), dropped=0)


def support(rows, thresholds=THRESHOLDS):
    """P2: on oil images, predictions with no weak contact to any XML are ignored."""
    filtered, dropped, kept_possible = [], 0, 0
    for row in rows:
        pred = row['pred']
        if row['oil']:
            kept = [p for p in pred if bool(contact(p['box'], row['truth']).any())]
            dropped += len(pred)-len(kept)
            kept_possible += len(kept)
            filtered.append(dict(row, pred=kept))
        else:
            filtered.append(row)
    summary = official(filtered, thresholds)
    summary['dropped'] = dropped
    summary['kept_on_oil_images'] = kept_possible
    return summary


def support_event(rows, rule='weak'):
    """P3: XML-event units, unknown ignored, one FP per alarmed no-oil image."""
    ordered, flags = [], []
    for row in rows:
        image = row['image']
        if not row['oil']:
            if row['pred']:
                top = max(float(p['score']) for p in row['pred'])
                ordered.append((top, image, -1, -1))
            continue
        matrix = iou_matrix([p['box'] for p in row['pred']], row['truth'])
        weak = None
        if rule == 'weak':
            weak = np.zeros_like(matrix, bool)
            for j, p in enumerate(row['pred']):
                weak[j] = contact(p['box'], row['truth'])
        for j, p in enumerate(row['pred']):
            hit = np.where(matrix[j] >= 0.5)[0] if rule == 'strict' else np.where(weak[j])[0]
            ordered.append((float(p['score']), image, j, tuple((image, int(k)) for k in hit)))
    ordered.sort(key=lambda r: (-r[0], r[1], r[2]))
    count_gt = sum(len(row['truth']) for row in rows)
    supported, hits, added = set(), [], []
    for entry in ordered:
        if entry[2] == -1:
            hits.append(0.)
            added.append(0)
            continue
        new = [k for k in entry[3] if k not in supported]
        if not new:
            continue  # unknown / already-supported: ignored, not a ranked entry
        supported.update(new)
        hits.append(1.)
        added.append(len(new))
    hits = np.asarray(hits, float)
    recall = np.cumsum(added)/count_gt if count_gt else np.zeros(len(hits))
    precision = np.cumsum(hits)/np.arange(1, len(hits)+1) if len(hits) else np.zeros(0)
    value, curve = _curve(recall, precision)
    return dict(ground_truth=count_gt, entries=len(hits), supported=len(supported),
                alarmed_negative_images=sum(1 for e in ordered if e[2] == -1),
                AP=value, curve=curve.tolist(), rule=rule)


def official_slow(rows, thresholds=THRESHOLDS):
    """Independent re-implementation for verification: plain loops, same contract."""
    per_image = {}
    count_gt = 0
    order = []
    for row in rows:
        image = row['image']
        per_image[image] = dict(truth=row['truth'], pred=row['pred'],
                                m=iou_matrix([p['box'] for p in row['pred']], row['truth']))
        count_gt += len(row['truth'])
        order.extend((float(p['score']), image, j) for j, p in enumerate(row['pred']))
    order.sort()
    order = sorted(order, key=lambda r: (-r[0], r[1], r[2]))
    ap = []
    for threshold in thresholds:
        taken = {image: set() for image in per_image}
        cumulative, hits = 0, []
        for _, image, j in order:
            ious = per_image[image]['m'][j]
            best, best_value = -1, -1.
            for k in range(len(ious)):
                if k in taken[image]:
                    continue
                if ious[k] > best_value:
                    best, best_value = k, ious[k]
            if best >= 0 and best_value >= threshold:
                taken[image].add(best)
                cumulative += 1
                hits.append(1.)
            else:
                hits.append(0.)
        if not order or not count_gt:
            ap.append(float('nan'))
            continue
        prec = np.cumsum(hits)/np.arange(1, len(hits)+1)
        rec = np.cumsum(hits)/count_gt
        env = np.maximum.accumulate(prec[::-1])[::-1]
        total = 0.
        for g in GRID:
            pos = int(np.searchsorted(rec, g, side='left'))
            total += env[pos] if pos < len(hits) else 0.
        ap.append(total/101)
    return dict(images=len(rows), ground_truth=count_gt, predictions=len(order),
                AP50=ap[0], AP75=ap[5], AP50_95=sum(ap)/len(ap), AP_by_iou=ap)
