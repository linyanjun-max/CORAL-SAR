"""CORAL selection on frozen candidates. No annotations or model runtime."""
import math


def iou(a, b):
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    return intersection / max(1e-12, (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)


def source_groups(rows):
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    tokens = {}
    for row in rows:
        i = row['image_index']
        names = sorted({x.strip().removesuffix('.SAFE') for x in row['product'].split(';') if x.strip()})
        if not names:
            raise ValueError('Each crop requires a product or explicit source-group identifier')
        tokens[i] = names
        for name in names:
            a, b = sorted((find(names[0]), find(name)))
            parent[b] = a
    groups = {}
    for i, names in tokens.items():
        groups.setdefault(find(names[0]), []).append(i)
    return groups


def allocate(rows, tau, policy='geometry', k=2):
    """Return native candidate indices and group budgets/greedy decisions.

    Policies: protected, K2, crop_geometry, pool, geometry (CORAL).
    Native candidate index is its zero-based position in the frozen export.
    Only box coordinates, native scores, crop IDs and provenance enter selection.
    """
    if policy not in ('protected', 'K2', 'crop_geometry', 'pool', 'geometry'):
        raise ValueError('Unknown allocation policy')
    if not math.isfinite(tau) or k < 0 or int(k) != k:
        raise ValueError('Invalid threshold or quota')
    by = {r['image_index']: r for r in rows}
    if len(by) != len(rows):
        raise ValueError('Duplicate crop ID')
    for row in rows:
        if len(row['boxes']) != len(row['scores']):
            raise ValueError('Box/score count mismatch')
        if not all(math.isfinite(q) and 0 <= q <= 1 for q in row['scores']):
            raise ValueError('Invalid native score')
        if not all(len(b) == 4 and all(math.isfinite(v) for v in b) and b[0] <= b[2] and b[1] <= b[3] for b in row['boxes']):
            raise ValueError('Invalid xyxy box')
    high = {i: [j for j, q in enumerate(r['scores']) if q >= tau] for i, r in by.items()}
    low = {i: [j for j, q in enumerate(r['scores']) if q < tau] if high[i] else [] for i, r in by.items()}
    chosen = {i: list(js) for i, js in high.items()}
    ledger = []
    groups = source_groups(rows) if policy in ('pool', 'geometry') else {str(i): [i] for i in by}
    geometric = policy in ('crop_geometry', 'geometry')
    for group, ids in groups.items():
        budget = 0 if policy == 'protected' else sum(min(k, len(low[i])) for i in ids)
        pool = {(i, j) for i in ids for j in low[i]}
        overlap = {(i, j): max((iou(by[i]['boxes'][j], by[i]['boxes'][h]) for h in high[i]), default=0.) if geometric else 0. for i, j in pool}
        decisions = []
        for step in range(budget):
            def rank(pair):
                i, j = pair
                q = by[i]['scores'][j]
                return (-q*(1-overlap[pair]), -q, i, j)
            i, j = min(pool, key=rank)
            q = by[i]['scores'][j]
            decisions.append(dict(step=step+1, image_index=i, candidate_index=j, native_score=q, max_iou=overlap[i, j], utility=q*(1-overlap[i, j])))
            chosen[i].append(j)
            pool.remove((i, j))
            if geometric:
                for ii, jj in pool:
                    if ii == i:
                        overlap[ii, jj] = max(overlap[ii, jj], iou(by[ii]['boxes'][jj], by[i]['boxes'][j]))
        ledger.append(dict(group=group, crop_ids=ids, budget=budget, decisions=decisions))
    assert all(bool(chosen[i]) == bool(high[i]) and set(high[i]) <= set(chosen[i]) for i in by)
    assert sum(map(len, chosen.values())) == sum(map(len, high.values())) + sum(x['budget'] for x in ledger)
    return chosen, ledger
