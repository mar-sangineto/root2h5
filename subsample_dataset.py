# Code created by Marina
"""
Draws smaller, reproducible subsamples from a flat Shower_data_*.h5 dataset (same
schema as Process_Extract.py's output: 'energy', 'truth_kinematics', one dataset per
calorimeter layer, all keyed by the same event index).

Meant to feed a dataset-size study: given one large dataset, produce several smaller
ones at chosen sizes so training runs at different N can be compared. Subsampling is
seeded (same seed -> same events every run) and nested (every event kept at size N is
also kept at any size M > N), so growing N never swaps out events -- differences in
downstream training are attributable to added data, not to a different sample.

Usage:
    python subsample_dataset.py --input train_full_detector.h5 \
        --output_dir subsamples --sizes 1000 5000 20000 100000

    # keep each subsample's truth-energy distribution close to the full file's:
    python subsample_dataset.py --input train_full_detector.h5 \
        --output_dir subsamples --sizes 1000 5000 20000 --stratify_bins 10
"""
import argparse
import os

import h5py
import numpy as np


def stratified_nested_order(energies, n_bins, seed):
    """Returns a permutation of range(len(energies)) such that every prefix of it is
    (approximately) stratified by energy quantile -- i.e. nested subsamples all keep
    roughly the full dataset's energy distribution, not just whatever the first N
    draws of a plain shuffle happen to contain.

    Each event gets a normalized rank in [0, 1) within its own quantile bin (a random
    permutation of the bin, divided by the bin size). Sorting all events by that rank
    means any prefix of length N includes ~N/n_total of every bin, for any N -- so
    n_bins=1 (the default) just reduces to a plain seeded nested shuffle.
    """
    n = len(energies)
    quantile_edges = np.quantile(energies, np.linspace(0, 1, n_bins + 1))
    quantile_edges[-1] += 1e-6  # include the max value in the last bin
    bin_idx = np.digitize(energies, quantile_edges[1:-1])

    rng = np.random.default_rng(seed)
    norm_rank = np.empty(n, dtype=np.float64)
    for b in range(n_bins):
        members = np.flatnonzero(bin_idx == b)
        if len(members) == 0:
            continue
        perm = rng.permutation(len(members))
        norm_rank[members] = perm / len(members)

    jitter = rng.uniform(0, 1e-9, size=n)  # deterministic tie-break across bins
    return np.argsort(norm_rank + jitter)


def write_subset(src, indices, out_path):
    indices = np.sort(indices)
    tmp_path = out_path + '.tmp'
    with h5py.File(tmp_path, 'w') as dst:
        for key in src.keys():
            kwargs = {}
            if src[key].compression:
                kwargs['compression'] = src[key].compression
            dst.create_dataset(key, data=src[key][indices], **kwargs)
        dst.create_dataset('source_index', data=indices.astype(np.int64))
    os.replace(tmp_path, out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', required=True, help='Source flat shower h5 (e.g. a train_*.h5)')
    parser.add_argument('--output_dir', default='.')
    parser.add_argument('--sizes', type=int, nargs='+', required=True,
                         help='Event counts to draw, e.g. --sizes 1000 5000 20000')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--stratify_bins', type=int, default=1,
                         help='Quantile bins on truth energy for stratified nested '
                              'sampling (1 = plain uniform nested sampling)')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(args.input))[0]

    with h5py.File(args.input, 'r') as src:
        n_total = src['energy'].shape[0]
        energies = src['energy'][:, 0]

        bad_sizes = [s for s in args.sizes if s > n_total]
        if bad_sizes:
            raise ValueError(f"Requested size(s) {bad_sizes} exceed dataset size ({n_total} events)")

        order = stratified_nested_order(energies, args.stratify_bins, args.seed)

        for size in sorted(set(args.sizes)):
            out_path = os.path.join(args.output_dir, f"{base_name}_n{size}.h5")
            write_subset(src, order[:size], out_path)
            print(f"Wrote {size} events -> {out_path}")


if __name__ == '__main__':
    main()
