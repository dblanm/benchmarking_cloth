"""Run the benchmark with the released fitted parameters and compare with Table III.

Each run is the authors' own command, `python -m bcm envs=... primitive=...
target=...`. The errors it writes are then computed a second time here, with an
independent PLY reader and SciPy k-d trees, from the saved cloth vertices.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from fetch_clouds import fetch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLOTHS = ["cotton_rag", "chequered_rag", "linen_rag"]  # cotton = "towel" in the paper
TASKS = ["dynamic", "quasi_static"]
# Table III of the paper: (CD, HD) means.
PAPER = {
    "mujoco3": {
        "dynamic": [(0.079, 0.167), (0.067, 0.154), (0.071, 0.154)],
        "quasi_static": [(0.079, 0.182), (0.076, 0.186), (0.083, 0.177)],
    },
    "bullet": {
        "dynamic": [(0.155, 0.206), (0.119, 0.242), (0.116, 0.235)],
        "quasi_static": [(0.097, 0.243), (0.094, 0.243), (0.078, 0.182)],
    },
    "sofa": {
        "dynamic": [(0.078, 0.194), (0.068, 0.178), (0.061, 0.150)],
        "quasi_static": [(0.089, 0.174), (0.102, 0.198), (0.073, 0.137)],
    },
}
CD = "chamfer_l1_cost_fabric_ls"
HD = "one_side_hausdorff_cost_fabric_ls"
TOLERANCE = 0.20


def read_ply(path):
    """Vertex positions of a PLY file (ascii or binary little endian)."""
    kinds = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8"}
    kinds.update({"uchar": "u1", "uint8": "u1", "int": "<i4", "uint": "<u4"})
    with open(path, "rb") as stream:
        fields, count, ascii_format, in_vertex = [], 0, False, False
        for raw in iter(stream.readline, b""):
            words = raw.decode("ascii").split()
            if words[0] == "format":
                ascii_format = words[1] == "ascii"
            elif words[0] == "element":
                in_vertex = words[1] == "vertex"
                if in_vertex:
                    count = int(words[2])
            elif words[0] == "property" and in_vertex:
                fields.append((words[2], kinds[words[1]]))
            elif words[0] == "end_header":
                break
        if ascii_format:
            table = np.loadtxt(stream, max_rows=count, ndmin=2)
            names = [name for name, _ in fields]
            return table[:, [names.index(axis) for axis in "xyz"]]
        table = np.frombuffer(stream.read(), dtype=np.dtype(fields), count=count)
        return np.stack([table[axis] for axis in "xyz"], axis=1).astype(float)


def contact_cutoff(target, task):
    """Frame at which the authors stop the dynamic comparison (bcm/utils.py)."""
    if task == "quasi_static":
        return 420
    with open(os.path.join(REPO, "bcm", "utils.py"), encoding="utf-8") as stream:
        found = re.search(rf'"{target}":\s+target = (\d+)', stream.read())
    return int(found.group(1))


def own_metrics(sequence, cloud_dir, cutoff):
    """CD (L1), HD (L2, as in the code) and HD (L1, as in Eq. 3) for each frame."""
    clouds = sorted(os.listdir(cloud_dir))
    steps, intervals = len(sequence) - 1, len(clouds) - 1
    ratio = steps / intervals
    rows, used = [], []
    for step in np.unique(np.linspace(0, steps, intervals, dtype=int)):
        if step >= cutoff * ratio:
            break
        index = int(step / ratio)
        tree = cKDTree(read_ply(os.path.join(cloud_dir, clouds[index])))
        manhattan = tree.query(sequence[step], p=1)[0]
        euclidean = tree.query(sequence[step], p=2)[0]
        rows.append((index, manhattan.mean(), euclidean.max(), manhattan.max()))
        used.append(step)
    table = pd.DataFrame(rows, columns=["cloud", "cd_l1", "hd_l2", "hd_l1"])
    return table, np.array(used)


def run_one(engine, task, target, data_path, out_dir, seed, reuse=False):
    """Run the authors' entry point once and return the per-frame errors."""
    name = f"{engine}_{task}_{target}_s{seed}"
    stored = os.path.join(out_dir, name + ".csv")
    if reuse and os.path.exists(stored):
        return pd.read_csv(stored)
    command = [sys.executable, "-m", "bcm", f"envs={engine}", f"primitive={task}"]
    command += [f"target={target}", f"data_path={data_path}", f"seed={seed}"]
    env = dict(os.environ)
    if engine == "mujoco3":
        # No images: the errors only need the vertices, and there is no display.
        command.append("envs.render_mode=None")
    if engine == "sofa":
        root = env.get("SOFA_ROOT", "/opt/sofa")
        bindings = os.path.join(root, "plugins", "SofaPython3", "lib")
        packages = os.path.join(bindings, "python3", "site-packages")
        env["PYTHONPATH"] = packages
        env["LD_LIBRARY_PATH"] = os.pathsep.join([os.path.join(root, "lib"), bindings])
    start = time.time()
    with open(os.path.join(out_dir, name + ".log"), "w", encoding="utf-8") as log:
        code = subprocess.run(
            command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
        ).returncode
    wall = time.time() - start
    results = os.path.join(REPO, "results")
    csv = os.path.join(results, f"{engine}_fabric_{target}_{task}_{seed}.csv")
    vertices = os.path.join(results, f"{engine}_{target}_{task}_{seed}_cloth_sequence.npy")
    if code != 0 or not os.path.exists(csv):
        print(f"[run] {name}: exit code {code}, no result; see {name}.log")
        return None
    theirs = pd.read_csv(csv)
    sequence = np.load(vertices)
    cloud_dir = os.path.join(data_path, target, task, "cloud")
    ours, used = own_metrics(sequence, cloud_dir, contact_cutoff(target, task))
    timing = np.load(os.path.join(results, f"{engine}_time_{target}_{seed}.npy"))
    frames = pd.DataFrame(
        {
            "engine": engine, "task": task, "target": target, "seed": seed,
            "cd": theirs[CD], "hd": theirs[HD],
            "own_cd": ours["cd_l1"], "own_hd": ours["hd_l2"], "own_hd_l1": ours["hd_l1"],
        }
    )
    frames.to_csv(stored, index=False)
    np.save(os.path.join(out_dir, name + "_vertices.npy"), sequence[used].astype(np.float32))
    os.remove(csv)
    os.remove(vertices)
    print(
        f"[run] {name}: {len(theirs)} frames (own {len(ours)}), "
        f"CD {theirs[CD].mean():.4f} (own {ours['cd_l1'].mean():.4f}), "
        f"HD {theirs[HD].mean():.4f} (own {ours['hd_l2'].mean():.4f}, "
        f"L1 {ours['hd_l1'].mean():.4f}), "
        f"{1000 * timing.mean():.1f} ms/step, {wall:.0f} s"
    )
    return frames


def summarise(frames, engines, tasks, cloths, complete):
    """Print the comparison with Table III and return the verdict."""
    print("\nengine   task          cloth          CD (paper)       HD (paper)")
    checks, means = [], {}
    for engine in engines:
        hits, cells = {"cd": 0, "hd": 0}, 0
        for task in tasks:
            for cloth in cloths:
                part = frames[
                    (frames.engine == engine)
                    & (frames.task == task)
                    & frames.target.str.startswith(cloth)
                ]
                if part.empty:
                    continue
                cells += 1
                text = f"{engine:8s} {task:13s} {cloth:14s}"
                paper = PAPER[engine][task][CLOTHS.index(cloth)]
                for key, value in zip(("cd", "hd"), paper):
                    mean = part[key].mean()
                    good = abs(mean - value) <= TOLERANCE * value
                    hits[key] += good
                    text += f" {mean:.3f}+-{part[key].std():.3f} ({value:.3f}){' ' if good else '*'}"
                means[engine, task, cloth] = part["cd"].mean()
                print(text)
        needed = 5 if complete else cells
        passed = cells > 0 and min(hits.values()) >= needed
        checks.append(passed)
        print(
            f"[check] {engine}: CD {hits['cd']}/{cells}, HD {hits['hd']}/{cells} cells "
            f"within {TOLERANCE:.0%} (need {needed}): {'ok' if passed else 'NOT ok'}"
        )
    if "bullet" in engines and "dynamic" in tasks:
        for engine in engines:
            if engine == "bullet":
                continue
            lower = all(
                means.get((engine, "dynamic", c), np.inf)
                < means.get(("bullet", "dynamic", c), -np.inf)
                for c in cloths
            )
            checks.append(lower)
            print(f"[check] dynamic CD of {engine} below bullet for every cloth: {lower}")
    groups = frames.groupby(["engine", "task", "target", "seed"])
    gap = max(
        abs(g.own_cd.mean() / g.cd.mean() - 1) + abs(g.own_hd.mean() / g.hd.mean() - 1)
        for _, g in groups
    )
    checks.append(gap <= 0.01)
    print(f"[check] own evaluator against the authors' values, largest gap: {gap:.2%}")
    print("(* = further than 20 % from the paper)")
    return all(checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", nargs="+", default=["mujoco3"], choices=list(PAPER))
    parser.add_argument("--cloths", nargs="+", default=["chequered_rag_0"])
    parser.add_argument("--tasks", nargs="+", default=["dynamic"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[123])
    parser.add_argument(
        "--reuse", action="store_true", help="keep the finished runs found in OUT_DIR"
    )
    args = parser.parse_args()
    if args.cloths == ["all"]:
        args.cloths = [f"{cloth}_{n}" for cloth in CLOTHS for n in range(3)]
    if args.tasks == ["all"]:
        args.tasks = TASKS

    out_dir = os.environ.get("OUT_DIR") or tempfile.mkdtemp()
    data_path = os.environ.get("DATA_PATH")
    if not data_path:
        data_path = os.path.join(tempfile.mkdtemp(), "clouds")
        fetch([(c, t) for c in args.cloths for t in args.tasks], data_path)

    frames, missing = [], 0
    for engine in args.engines:
        for task in args.tasks:
            for target in args.cloths:
                for seed in args.seeds:
                    part = run_one(
                        engine, task, target, data_path, out_dir, seed, args.reuse
                    )
                    if part is None:
                        missing += 1
                    else:
                        frames.append(part)
    if not frames:
        print("[demo] RESULT: FAIL (no run finished)")
        return 1
    frames = pd.concat(frames, ignore_index=True)
    cloths = [c for c in CLOTHS if any(t.startswith(c) for t in args.cloths)]
    complete = len(cloths) == 3 and len(args.tasks) == 2
    passed = summarise(frames, args.engines, args.tasks, cloths, complete) and not missing
    table = frames.groupby(["engine", "task", "target", "seed"]).mean(numeric_only=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as stream:
        json.dump(json.loads(table.reset_index().to_json(orient="records")), stream, indent=1)
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
