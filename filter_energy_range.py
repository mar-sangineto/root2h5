# Code created by Marina
"""
Keep only events whose truth energy falls in [--e_min, --e_max] (GeV) from an
existing flat shower h5. Useful when a joined dataset mixes productions with
different energy ranges (e.g. some fixed-eta/phi batches sampled 1-100 GeV
alongside others sampled 50-100 GeV) and you want a single, homogeneous
energy range for training.

Usage:
    python filter_energy_range.py --input fixed_HitElectron_L3.h5 \
        --output fixed_HitElectron_L3_50to100.h5 --e_min 50 --e_max 100
"""
import argparse
import os

import h5py
import numpy as np


def with_event_count(path, n_events):
    """Stamps the actual event count into a filename ('foo.h5' -> 'foo_12345events.h5')."""
    base, ext = os.path.splitext(path)
    return f"{base}_{n_events}events{ext}"


def filter_energy_range(input_h5, output_h5, e_min, e_max):
    output_tmp = output_h5 + '.tmp'
    with h5py.File(input_h5, 'r') as f_in:
        energy = f_in['energy'][:].ravel()
        mask = (energy >= e_min) & (energy <= e_max)
        n_total = len(energy)
        n_kept = int(mask.sum())

        # Write under a .tmp name and only rename to the final name on success, so a
        # concurrent reader never sees a half-written or truncated file at the real path.
        with h5py.File(output_tmp, 'w') as f_out:
            for key in f_in.keys():
                ds = f_in[key]
                f_out.create_dataset(key, data=ds[:][mask], compression=ds.compression)

    output_h5 = with_event_count(output_h5, n_kept)
    os.replace(output_tmp, output_h5)

    print(f"{input_h5} -> {output_h5}")
    print(f"  energy range: [{e_min}, {e_max}] GeV")
    print(f"  events: {n_kept} / {n_total} kept ({100 * n_kept / n_total:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', required=True, help='Source flat shower h5 file')
    parser.add_argument('--output', required=True, help='Destination energy-filtered h5 file')
    parser.add_argument('--e_min', type=float, required=True, help='Minimum truth energy to keep (GeV)')
    parser.add_argument('--e_max', type=float, required=True, help='Maximum truth energy to keep (GeV)')
    args = parser.parse_args()

    filter_energy_range(args.input, args.output, args.e_min, args.e_max)


if __name__ == '__main__':
    main()
