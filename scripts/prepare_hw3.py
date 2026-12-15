"""Export an anonymous local proxy-task sample from existing rendered split membership."""

import argparse
import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local

import numpy as np
import yt.wrapper as yt

HISTORY = np.array([-1.5, -1.0, -0.5, -0.25])
FUTURE = np.arange(0.5, 3.1, 0.5)
ANCHOR = 20


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def project(row):
    """Interpolate odometry in the anchor frame with disjoint history/target windows."""
    dt = row["frame_dt_s"]
    if dt is None or not 0.09 <= dt <= 0.11:
        return None
    track = np.column_stack((row["ego_x"], row["ego_y"])).astype(float)
    if (len(track) - 1 - ANCHOR) * dt < FUTURE[-1]:
        return None
    yaw = row["ego_yaw"][ANCHOR]
    if yaw is None or not np.isfinite(yaw):
        return None
    c, s = np.cos(yaw), np.sin(yaw)
    local = (track - track[ANCHOR]) @ np.array([[c, -s], [s, c]])
    axis = (np.arange(len(track)) - ANCHOR) * dt
    times = np.r_[HISTORY, FUTURE]
    xy = np.column_stack([np.interp(times, axis, column) for column in local.T])
    return xy if np.isfinite(xy).all() else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("proxy", "train", "val", "tracks", "out"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--train-limit", type=int, default=9000)
    p.add_argument("--val-limit", type=int, default=2500)
    args = p.parse_args()
    logging.getLogger("Yt").setLevel(logging.WARNING)

    def client():
        return yt.YtClient(proxy=args.proxy)

    reader = client()
    tables = [args.train, args.val, args.tracks]

    def revisions():
        return [
            (str(reader.get(t + "/@id")), int(reader.get(t + "/@content_revision"))) for t in tables
        ]

    rev = revisions()
    members = {}
    seen = set()
    ride_sets = []
    for split, table, limit in [
        ("train", args.train, args.train_limit),
        ("test", args.val, args.val_limit),
    ]:
        cols = ["scene_uuid", "rover", "ride_date", "ride_time", "traj_cluster", "context"]
        rows = list(reader.read_table(yt.TablePath(table, columns=cols), format=yt.JsonFormat()))
        entries = []
        rides = set()
        for r in rows:
            uid = r["scene_uuid"]
            if not uid or uid in seen or any(r[k] is None for k in cols[1:]):
                raise ValueError("Incomplete or duplicate rendered membership")
            seen.add(uid)
            ride = digest(json.dumps([r[k] for k in ("rover", "ride_date", "ride_time")]))
            rides.add(ride)
            entries.append((digest("hw3-v1/" + uid), uid, ride, r["traj_cluster"], r["context"]))
        ride_sets.append(rides)
        for _, uid, ride, cluster, context in sorted(entries)[:limit]:
            members[uid] = (ride, cluster, context, split)
        print(split, "rendered", len(rows), "sampled", min(limit, len(rows)), flush=True)
    if ride_sets[0] & ride_sets[1]:
        raise ValueError("Source train/test share rides")

    positions = []
    matched = set()
    ids = yt.TablePath(args.tracks, columns=["scene_uuid"])
    for i, row in enumerate(reader.read_table(ids, format=yt.JsonFormat())):
        uid = row["scene_uuid"]
        if uid in members:
            if uid in matched:
                raise ValueError("Duplicate track key")
            matched.add(uid)
            positions.append(i)
    if matched != set(members):
        raise ValueError(f"Missing tracks for {len(members) - len(matched)} rendered scenes")
    print("Matched metadata", len(positions), flush=True)

    worker = local()

    def fetch(batch):
        if not hasattr(worker, "reader"):
            worker.reader = client()
        ranges = [
            {"lower_limit": {"row_index": i}, "upper_limit": {"row_index": i + 1}} for i in batch
        ]
        path = yt.TablePath(
            args.tracks,
            ranges=ranges,
            columns=["scene_uuid", "ego_x", "ego_y", "ego_yaw", "frame_dt_s"],
        )
        return [
            (row["scene_uuid"], project(row))
            for row in worker.reader.read_table(path, format=yt.JsonFormat())
        ]

    tracks = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for batch in pool.map(fetch, [positions[i : i + 48] for i in range(0, len(positions), 48)]):
            for uid, xy in batch:
                if uid in tracks:
                    raise ValueError("Duplicate returned trajectory")
                tracks[uid] = xy
            if len(tracks) % (48 * 40) == 0:
                print("Projected", len(tracks), "/", len(positions), flush=True)
    if set(tracks) != matched or revisions() != rev:
        raise ValueError("Incomplete read or source revision changed")
    keys = sorted((k for k in tracks if tracks[k] is not None), key=digest)
    xy = np.stack([tracks[k] for k in keys])
    ride, cluster, context, split = zip(*(members[k] for k in keys), strict=True)
    with Path(args.out).open("xb") as f:
        np.savez_compressed(
            f,
            history=xy[:, : len(HISTORY)],
            future=xy[:, len(HISTORY) :],
            ride=ride,
            cluster=np.array(cluster, dtype=int),
            context=context,
            split=split,
        )
    print("Exported", len(keys), "invalid trajectory", len(members) - len(keys))


if __name__ == "__main__":
    main()
