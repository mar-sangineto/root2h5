# Code created by Marina
"""
Usage:
    python join_simulations_faster.py --output_dir /eos/user/m/msangine/data/lorenzetti/h5/joined_faster
    python join_simulations_faster.py --output_dir /tmp/join_test --limit 2 --mode train+master
"""
import argparse
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_DIR = "/eos/user/m/msangine/data/lorenzetti"
# uproot/awkward (needed by Process_Extract.py) live here, not in .venv
DEFAULT_PYTHON = "/eos/user/m/msangine/data/venv/bin/python3"

STATUS_KEYS = ("eta_min", "eta_max", "phi_min", "phi_max", "energy_min", "energy_max")


def find_esd_dir(root_dir):
    """Finds the step_N folder under root_dir that actually contains .root files.

    ESD .root files live in step_2 for every production sampled so far; step_3/step_4 are
    consistently empty (leftover from an earlier stage-numbering scheme). Prefer step_2, but
    fall back to step_3/step_4 if a batch ever deviates from that.
    """
    root_dir = Path(root_dir)
    for step in ("step_2", "step_3", "step_4"):
        candidate = root_dir / step
        if candidate.is_dir() and any(candidate.glob("*.root")):
            return candidate
    # Nothing found yet (e.g. dir doesn't exist) -- default to step_2, the observed norm.
    return root_dir / "step_2"


def parse_status(status_path):
    text = status_path.read_text(errors="ignore")
    values = {}
    for key in STATUS_KEYS:
        m = re.search(rf"^{key}:\s*([^\n]+)", text, re.MULTILINE)
        if m:
            values[key] = m.group(1).strip()
    return values


def discover_batches(base_dir):
    """Find every subdirectory with a status.txt AND a non-empty ESD (step_N) folder."""
    batches = []
    for status_path in sorted(Path(base_dir).glob("*/status.txt")):
        batch_dir = status_path.parent
        esd_dir = find_esd_dir(batch_dir)
        root_files = sorted(esd_dir.glob("*.root")) if esd_dir.is_dir() else []
        if not root_files:
            print(f"[skip] {batch_dir.name}: no .root files under {esd_dir}")
            continue

        status = parse_status(status_path)
        required = ("eta_min", "eta_max", "phi_min", "phi_max")
        if not all(k in status for k in required):
            print(f"[skip] {batch_dir.name}: status.txt missing eta/phi fields")
            continue

        batches.append({
            "name": batch_dir.name,
            "esd_dir": esd_dir,
            "n_root_files": len(root_files),
            "eta_min": float(status["eta_min"]),
            "eta_max": float(status["eta_max"]),
            "phi_min": float(status["phi_min"]),
            "phi_max": float(status["phi_max"]),
            "energy_min": status.get("energy_min"),
            "energy_max": status.get("energy_max"),
        })
    return batches


def classify(batches, point_decimals=3):
    """Group batches: fixed-point batches sharing the exact same (eta, phi) merge together;
    everything else ('full detector', any real eta/phi range) merges into one group."""
    groups = {}
    for b in batches:
        is_point = (round(b["eta_min"], point_decimals) == round(b["eta_max"], point_decimals)
                    and round(b["phi_min"], point_decimals) == round(b["phi_max"], point_decimals))
        if is_point:
            eta_pt = round(b["eta_min"], point_decimals)
            phi_pt = round(b["phi_min"], point_decimals)
            tag = f"fixed_eta{eta_pt}_phi{phi_pt}"
        else:
            tag = "full_detector"
        groups.setdefault(tag, []).append(b)
    return groups


def with_event_count(path, n_events):
    """Stamps the actual event count into a filename ('foo.h5' -> 'foo_12345events.h5')."""
    return path.with_name(f"{path.stem}_{n_events}events{path.suffix}")


def split_train_test(final_h5, output_dir, tag, train_frac=0.8):
    # Write under .tmp names and only rename to the final names on success, so a
    # concurrent reader never sees a half-written or truncated file at the real path.
    train_path = output_dir / f"train_{tag}.h5"
    test_path = output_dir / f"test_{tag}.h5"
    train_tmp = train_path.with_suffix(train_path.suffix + ".tmp")
    test_tmp = test_path.with_suffix(test_path.suffix + ".tmp")
    with h5py.File(final_h5, "r") as f:
        n = f["energy"].shape[0]
        n_train = int(n * train_frac)
        keys = list(f.keys())
        with h5py.File(train_tmp, "w") as f_train, h5py.File(test_tmp, "w") as f_test:
            for key in keys:
                f_train.create_dataset(key, data=f[key][:n_train])
                f_test.create_dataset(key, data=f[key][n_train:])
    train_path = with_event_count(train_path, n_train)
    test_path = with_event_count(test_path, n - n_train)
    train_tmp.rename(train_path)
    test_tmp.rename(test_path)
    print(f"[{tag}] train/test split: {n_train}/{n - n_train} events -> "
          f"{train_path.name}, {test_path.name}")


def check_uniqueness(final_h5, tag):
    with h5py.File(final_h5, "r") as f:
        layer_keys = [k for k in f.keys() if k not in ("energy", "truth_kinematics")]
        n = f["energy"].shape[0]
        sums = np.stack([f[k][:].reshape(n, -1).sum(1) for k in layer_keys], axis=1)
    uniq = np.unique(sums.round(3), axis=0)
    pct = 100 * len(uniq) / len(sums) if len(sums) else 0.0
    print(f"[{tag}] uniqueness check: {len(uniq)}/{len(sums)} unique layer-energy vectors ({pct:.1f}%)")
    if pct < 99.0:
        print(f"[{tag}] [WARNING] significant duplicate events -- check for overlapping input batches")


def run_group(tag, batches, output_dir, step_size, python_exe, mode):
    total_files = sum(b["n_root_files"] for b in batches)
    print(f"\n=== Group '{tag}': {len(batches)} batches, {total_files} root files ===")
    for b in batches:
        print(f"  - {b['name']} ({b['n_root_files']} files) "
              f"eta=[{b['eta_min']},{b['eta_max']}] phi=[{b['phi_min']},{b['phi_max']}]")

    work_dir = output_dir / f"_work_{tag}"
    work_dir.mkdir(parents=True, exist_ok=True)
    input_dirs = [str(b["esd_dir"]) for b in batches]

    subprocess.run(
        [python_exe, str(SCRIPT_DIR / "Process_Extract.py"),
         "--input_dir", *input_dirs, "--step", str(step_size),
         "--output_dir", str(work_dir), "--mode", mode],
        check=True,
    )

    # Process_Extract.py now stamps its own event count into the output filename
    # (e.g. 'Shower_data_Electron_12345events.h5'), so glob for it and carry that same
    # '_<N>events' suffix over to the tagged name, instead of assuming a bare default name.
    final_candidates = sorted(work_dir.glob("Shower_data_Electron*.h5"))
    if not final_candidates:
        raise FileNotFoundError(f"Expected a Shower_data_Electron*.h5 was not produced for group '{tag}' in {work_dir}")
    final_h5 = final_candidates[0]
    count_suffix = final_h5.stem[len("Shower_data_Electron"):]  # e.g. '_12345events'

    config_json = work_dir / "detector_geometry_config.json"
    master_candidates = sorted(work_dir.glob("Master_ESD*.h5"))
    master_h5 = master_candidates[0] if master_candidates else None

    tagged_final = output_dir / f"Shower_data_{tag}{count_suffix}.h5"
    final_h5.rename(tagged_final)
    if config_json.exists():
        config_json.rename(output_dir / f"detector_geometry_config_{tag}.json")
    if master_h5 is not None:
        master_count_suffix = master_h5.stem[len("Master_ESD"):]
        master_h5.rename(output_dir / f"Master_ESD_{tag}{master_count_suffix}.h5")
    work_dir.rmdir()

    split_train_test(tagged_final, output_dir, tag)
    check_uniqueness(tagged_final, tag)
    return tag


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base_dir", type=str, default=DEFAULT_BASE_DIR)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--step", type=int, default=2000, help="uproot chunk size")
    parser.add_argument("--limit", type=int, default=None,
                         help="cap batches per group, for a quick validation run")
    parser.add_argument("--python", type=str, default=DEFAULT_PYTHON,
                         help="python interpreter with uproot/awkward/h5py for the subprocess steps")
    parser.add_argument("--workers", type=int, default=4,
                         help="how many groups to process concurrently (match request_cpus)")
    parser.add_argument("--mode", choices=["train", "train+master"], default="train",
                         help="'train': only the final cropped training h5 per group. "
                              "'train+master': also keep the full-grid Master_ESD_<tag>.h5 for analysis.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    batches = discover_batches(args.base_dir)
    print(f"Discovered {len(batches)} usable batches under {args.base_dir}")

    groups = classify(batches)
    print("Grouped into: " + ", ".join(f"{tag} ({len(b)} batches)" for tag, b in groups.items()))

    if args.limit:
        groups = {tag: b[:args.limit] for tag, b in groups.items()}

    errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_group, tag, group_batches, output_dir, args.step, args.python, args.mode): tag
            for tag, group_batches in groups.items()
        }
        for future in as_completed(futures):
            tag = futures[future]
            try:
                future.result()
                print(f"[{tag}] done.")
            except Exception as e:
                print(f"[{tag}] [ERROR] {e}")
                errors.append(tag)

    if errors:
        print(f"\n[ERROR] {len(errors)} group(s) failed: {', '.join(errors)}")
        sys.exit(1)


if __name__ == "__main__":
    sys.exit(main())
