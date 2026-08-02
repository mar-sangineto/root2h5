# Code created by Marina
"""
Checks whether the events in one or more new Shower_data_*.h5 files are actually new
relative to an existing base dataset (same schema as Process_Extract.py's output),
using a per-event signature -- the rounded sum of each layer's energy, the same check
already used by join_simulations_faster.py's uniqueness check. Events whose signature
already occurred (in the base file, or earlier in --new_files) are dropped; if any
unique new events remain, writes base + unique-new-events out as a bigger dataset.

Meant to grow a dataset for a dataset-size study without accidentally re-adding events
that came from overlapping simulation batches.

Usage:
    python merge_unique_datasets.py --base train_full_detector.h5 \
        --new_files train_batch2.h5 train_batch3.h5 \
        --output train_full_detector_grown.h5
"""
import argparse
import os

import h5py
import numpy as np


def get_layer_keys(f):
    return sorted(k for k in f.keys() if k not in ('energy', 'truth_kinematics', 'source_index'))


def event_signatures(f, layer_keys, round_decimals):
    n = f['energy'].shape[0]
    sums = np.stack([f[k][:].reshape(n, -1).sum(1) for k in layer_keys], axis=1)
    return [tuple(row) for row in sums.round(round_decimals)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', required=True, help='Existing flat shower h5 to grow')
    parser.add_argument('--new_files', nargs='+', required=True,
                         help='Candidate h5 file(s) to check against --base and merge in')
    parser.add_argument('--output', required=True)
    parser.add_argument('--round_decimals', type=int, default=3,
                         help='Rounding used on layer-energy sums for duplicate detection')
    args = parser.parse_args()

    with h5py.File(args.base, 'r') as base_f:
        layer_keys = get_layer_keys(base_f)
        base_keys = [k for k in base_f.keys() if k != 'source_index']
        seen = set(event_signatures(base_f, layer_keys, args.round_decimals))
        n_base = base_f['energy'].shape[0]

        opened_files = []
        pieces = []  # (h5py.File, sorted keep-indices) per --new_files entry, in order
        total_new = 0
        total_dup = 0
        try:
            for path in args.new_files:
                nf = h5py.File(path, 'r')
                opened_files.append(nf)
                nf_layer_keys = get_layer_keys(nf)
                if nf_layer_keys != layer_keys:
                    raise ValueError(f"{path} has different layers than base: "
                                      f"{nf_layer_keys} vs {layer_keys}")

                sigs = event_signatures(nf, layer_keys, args.round_decimals)
                keep = []
                for i, sig in enumerate(sigs):
                    if sig in seen:
                        total_dup += 1
                        continue
                    seen.add(sig)
                    keep.append(i)
                keep.sort()
                total_new += len(keep)
                pieces.append((nf, keep))
                print(f"{path}: {len(keep)} new unique events, {len(sigs) - len(keep)} duplicates")

            if total_new == 0:
                print("No new unique events found across --new_files; nothing to merge.")
                return

            n_final = n_base + total_new
            out_tmp = args.output + '.tmp'
            with h5py.File(out_tmp, 'w') as dst:
                for key in base_keys:
                    shape = (n_final,) + base_f[key].shape[1:]
                    kwargs = {}
                    if base_f[key].compression:
                        kwargs['compression'] = base_f[key].compression
                    ds = dst.create_dataset(key, shape=shape, dtype=base_f[key].dtype, **kwargs)
                    ds[:n_base] = base_f[key][:]

                    cursor = n_base
                    for nf, keep in pieces:
                        if not keep:
                            continue
                        ds[cursor:cursor + len(keep)] = nf[key][keep]
                        cursor += len(keep)
            os.replace(out_tmp, args.output)
        finally:
            for nf in opened_files:
                nf.close()

    print(f"Merged dataset: {n_base} base + {total_new} new unique = {n_base + total_new} "
          f"events -> {args.output}")
    if total_dup:
        print(f"Skipped {total_dup} duplicate event(s) across new files.")


if __name__ == '__main__':
    main()
