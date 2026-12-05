"""Compare acquisition rules on a private, already-rendered trajectory sample."""

import argparse
import csv
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

SEEDS = (11, 29, 47, 71, 97)
BASE = 256
PILOT = (24, 48)
EXTRA = (48, 144, 288)
ROUNDSIZE = 24
POLICIES = ("random", "stratified", "adaptive")
HORIZONS = np.arange(0.5, 3.1, 0.5)


def features(history):
    flat = history.reshape(len(history), -1)
    # Short- and long-window velocities. Interactions allow simple curved motion.
    vx, vy = (-history[:, -1] / 0.25).T
    return np.column_stack((flat, vx * abs(vx), vx * vy, vy * abs(vy)))


def fit_predict(x, y, train, evaluate):
    """Multi-output ridge, including standardization fitted only on selected rows."""
    a = x[train]
    mu, sigma = a.mean(axis=0), a.std(axis=0).clip(1e-6)
    a = (a - mu) / sigma
    target = y[train].reshape(len(train), -1)
    center = target.mean(axis=0)
    gram = np.einsum("ni,nj->ij", a, a)
    rhs = np.einsum("ni,nj->ij", a, target - center)
    weights = np.linalg.solve(gram + np.eye(a.shape[1]), rhs)
    pred = np.einsum("ni,ij->nj", (x[evaluate] - mu) / sigma, weights) + center
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite trajectory prediction")
    return pred.reshape(-1, len(HORIZONS), 2)


def errors(pred, y):
    dist = np.linalg.norm(pred - y, axis=2)
    return dist.mean(axis=1), dist[:, -1]


def write_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def split_rows(data):
    ride, split = data["ride"], data["split"]
    if not set(split) == {"train", "test"}:
        raise ValueError("Both original splits are required")
    # Prepare exports a hash of the ride, so this split is stable across seeds.
    valid_ride = np.array([int(key[:8], 16) % 5 == 0 for key in ride])
    groups = [
        np.flatnonzero(mask)
        for mask in (
            (split == "train") & ~valid_ride,
            (split == "train") & valid_ride,
            split == "test",
        )
    ]
    for i, group in enumerate(groups):
        if not len(group) or any(set(ride[group]) & set(ride[g]) for g in groups[:i]):
            raise ValueError("Invalid ride split")
    return groups


def stratified_order(pool, common, cells):
    queues = defaultdict(deque)
    for i in pool:
        queues[cells[i]].append(i)
    counts = Counter(cells[i] for i in common)
    order = []
    while len(order) < max(EXTRA):
        key = min((k for k in queues if queues[k]), key=lambda k: (counts[k], k))
        order.append(queues[key].popleft())
        counts[key] += 1
    return order


def adaptive_order(queues, slopes):
    taken = np.zeros(len(queues), dtype=int)
    order = []
    while len(order) < max(EXTRA):
        left = [g for g, q in enumerate(queues) if len(q) - taken[g] >= ROUNDSIZE]
        if not left:
            raise ValueError("Insufficient candidate support for acquisition")
        # Fitted gain(n) = slope * log(1 + n / pilot_step); pilots already paid for.
        n = PILOT[-1] + taken
        gain = slopes * np.log1p(ROUNDSIZE / (PILOT[0] + n))
        group = max(left, key=lambda g: (gain[g], -taken[g], -g))
        start = taken[group]
        order.extend(queues[group][start : start + ROUNDSIZE])
        taken[group] += ROUNDSIZE
    return order


def selections(seed, train, val, cluster, cells, rides, domains, x, y):
    rng = np.random.default_rng(seed)
    counts = Counter()
    ranked = []
    for i in rng.permutation(train):
        key = (rides[i], cells[i])
        if counts[key] < 3:
            ranked.append(i)
            counts[key] += 1
    base = ranked[:BASE]
    arms = [[i for i in ranked[BASE:] if cluster[i] == g] for g in domains]
    if min(map(len, arms)) < PILOT[-1] + max(EXTRA):
        raise ValueError("A pilot cluster cannot support all requested budgets")
    base_ade = errors(fit_predict(x, y, base, val), y[val])[0].mean()
    slopes = []
    pilots = []
    log_n = np.log1p(np.array(PILOT) / PILOT[0])
    for group, arm in enumerate(arms):
        ade = [errors(fit_predict(x, y, base + arm[:n], val), y[val])[0].mean() for n in PILOT]
        slope = max(0.0, float(log_n @ (base_ade - np.array(ade)) / (log_n @ log_n)))
        slopes.append(slope)
        for n, value in zip(PILOT, ade, strict=True):
            pilots.append(
                dict(
                    seed=seed,
                    group=f"G{group + 1}",
                    added=n,
                    base_val_ade=base_ade,
                    val_ade=value,
                    slope=slope,
                )
            )
    common = base + [i for arm in arms for i in arm[: PILOT[-1]]]
    queues = [arm[PILOT[-1] :] for arm in arms]
    remaining = {i for q in queues for i in q}
    pool = [i for i in ranked if i in remaining]
    orders = dict(
        random=pool[: max(EXTRA)],
        stratified=stratified_order(pool, common, cells),
        adaptive=adaptive_order(queues, np.array(slopes)),
    )
    output = []
    for policy, order in orders.items():
        for budget in EXTRA:
            picked = common + order[:budget]
            if len(set(picked)) != BASE + len(domains) * PILOT[-1] + budget:
                raise ValueError("Selection contains duplicates or exceeds budget")
            allocation = [sum(cluster[i] == g for i in order[:budget]) for g in domains]
            output.append((seed, policy, budget, picked, allocation))
    return output, pilots


def ride_interval(delta, rides):
    _, inv = np.unique(rides, return_inverse=True)
    sums = np.bincount(inv, weights=delta)
    sizes = np.bincount(inv)
    rng = np.random.default_rng(2026)
    idx = rng.integers(len(sizes), size=(2000, len(sizes)))
    means = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def chart(path, summary):
    colors = dict(random="#1f6695", stratified="#ab6216", adaptive="#217650")
    values = [r["ade"] for r in summary]
    lo, hi = min(values) - 0.002, max(values) + 0.002

    def y(v):
        return 175 - 125 * (v - lo) / (hi - lo)

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="620" height="235" viewBox="0 0 620 235">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="12" fill="#222">',
        '<text x="12" y="18">Test ADE, м · среднее пяти запусков · ниже лучше</text>',
    ]
    for tick in np.linspace(lo, hi, 4):
        pos = y(tick)
        parts += [
            f'<path d="M66 {pos}h355" stroke="#ddd"/>',
            f'<text x="8" y="{pos + 4}">{tick:.3f}</text>',
        ]
    for j, p in enumerate(POLICIES):
        rows = [r for r in summary if r["policy"] == p]
        points = [(80 + (r["budget"] - rows[0]["budget"]) * 1.3, y(r["ade"])) for r in rows]
        coords = " ".join(f"{a},{b}" for a, b in points)
        parts.append(
            f'<polyline points="{coords}" fill="none" stroke="{colors[p]}" stroke-width="2"/>'
        )
        for (a, b), row in zip(points, rows, strict=True):
            parts.append(f'<circle cx="{a}" cy="{b}" r="3" fill="{colors[p]}"/>')
            if j == 0:
                parts.append(f'<text x="{a - 10}" y="198">{row["budget"]}</text>')
        parts.append(f'<text x="453" y="{65 + 24 * j}" fill="{colors[p]}">{p}</text>')
    parts += ['<text x="145" y="223">Число обучающих сцен</text>', "</g></svg>"]
    path.write_text("\n".join(parts) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.sample, allow_pickle=False) as data:
        history, y, rides, cluster, context = [
            data[k] for k in ("history", "future", "ride", "cluster", "context")
        ]
        train, val, test = split_rows(data)
    x = features(history)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite trajectory")
    counts = Counter(cluster[train])
    domains = sorted(counts, key=lambda c: (-counts[c], c))[:3]
    cells = list(zip(cluster.tolist(), context.tolist(), strict=True))
    plans, pilots = [], []
    for seed in SEEDS:
        runs, curves = selections(seed, train, val, cluster, cells, rides, domains, x, y)
        plans.extend(runs)
        pilots.extend(curves)

    # All acquisition decisions are frozen before the test labels are accessed.
    records, scores = [], defaultdict(list)
    for seed, policy, extra, picked, allocation in plans:
        predictions = fit_predict(x, y, picked, np.r_[val, test])
        val_ade, _ = errors(predictions[: len(val)], y[val])
        ade, fde = errors(predictions[len(val) :], y[test])
        scores[policy, extra].append(ade)
        records.append(
            dict(
                seed=seed,
                policy=policy,
                budget=len(picked),
                val_ade=val_ade.mean(),
                ade=ade.mean(),
                fde=fde.mean(),
                **{f"extra_G{g + 1}": n for g, n in enumerate(allocation)},
            )
        )
    summary = []
    for policy in POLICIES:
        for budget in sorted({r["budget"] for r in records}):
            subset = [r for r in records if r["policy"] == policy and r["budget"] == budget]
            summary.append(
                dict(
                    policy=policy,
                    budget=budget,
                    val_ade=np.mean([r["val_ade"] for r in subset]),
                    ade=np.mean([r["ade"] for r in subset]),
                    ade_sd=np.std([r["ade"] for r in subset], ddof=1),
                    fde=np.mean([r["fde"] for r in subset]),
                )
            )
    contrasts = {}
    for baseline in ("random", "stratified"):
        delta = np.mean(scores["adaptive", max(EXTRA)], axis=0) - np.mean(
            scores[baseline, max(EXTRA)], axis=0
        )
        contrasts[baseline] = dict(delta_m=delta.mean(), ci95_m=ride_interval(delta, rides[test]))
    cv = -history[test, -1, None, :] / 0.25 * HORIZONS[None, :, None]
    cv_ade, cv_fde = errors(cv, y[test])
    diagnostic = dict(
        splits={
            name: dict(scenes=len(idx), rides=len(set(rides[idx])))
            for name, idx in zip(("train", "validation", "test"), (train, val, test), strict=True)
        },
        group_sizes={f"G{i + 1}": counts[g] for i, g in enumerate(domains)},
        constant_velocity=dict(ade=cv_ade.mean(), fde=cv_fde.mean()),
        adaptive_minus_baseline=contrasts,
    )
    write_csv(args.output / "pilot_curves.csv", pilots)
    write_csv(args.output / "runs.csv", records)
    write_csv(args.output / "summary.csv", summary)
    (args.output / "diagnostics.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
    chart(args.output / "ade.svg", summary)
    print(json.dumps(diagnostic, indent=2))


if __name__ == "__main__":
    main()
