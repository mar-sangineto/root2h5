# Code created by Marina
"""
Build a reduced-layer h5 file by keeping only a subset of calorimeter layer
datasets (+ energy + truth_kinematics) from an existing flat shower h5
(the train_*/test_*Electron.h5 layout produced by Convert_to_shower_data.py).

Usage:
    python filter_shower_layers.py --input train_fixed45kElectron.h5 \
        --output train_fixed45kElectron_L3.h5 --layers L3

    python filter_shower_layers.py --input test_fixed45kElectron.h5 \
        --output test_fixed45kElectron_L4.h5 --layers EMB1,EMB2,EMB3,TileCal1

    python filter_shower_layers.py --input test_fixed45kElectron.h5 \
        --output test_fixed45kElectron_L7.h5 --layers L7
"""
import argparse
import os

import h5py

# L3/L4 are plan section 5.2's Option A/B. L7 is every layer with any occupancy at all
# (active + half-on, per the notebook's build_layer_profile()) -- the 10 always-dead
# layers (EMEC1-3, HEC1-3, PSE, TileExt1-3) dropped, nothing else.
LAYER_PRESETS = {
    'L3': ['EMB1', 'EMB2', 'EMB3'],                # Option A: EM-only
    'L4': ['EMB1', 'EMB2', 'EMB3', 'TileCal1'],    # Option B: EM + first hadronic leakage
    'L7': ['EMB1', 'EMB2', 'EMB3', 'PSB', 'TileCal1', 'TileCal2', 'TileCal3'],  # Option C: all non-dead layers
}

NON_LAYER_KEYS = ('energy', 'truth_kinematics')


def resolve_layers(layers_arg):
    if layers_arg in LAYER_PRESETS:
        return LAYER_PRESETS[layers_arg]
    return [name.strip() for name in layers_arg.split(',') if name.strip()]


def with_event_count(path, n_events):
    """Stamps the actual event count into a filename ('foo.h5' -> 'foo_12345events.h5')."""
    base, ext = os.path.splitext(path)
    return f"{base}_{n_events}events{ext}"


def filter_shower_layers(input_h5, output_h5, keep_layers):
    with h5py.File(input_h5, 'r') as f_in:
        missing = [layer for layer in keep_layers if layer not in f_in]
        if missing:
            raise KeyError(f"Layers not found in {input_h5}: {missing}")

        n_events = f_in[keep_layers[0]].shape[0]
        for key in list(keep_layers) + list(NON_LAYER_KEYS):
            if f_in[key].shape[0] != n_events:
                raise ValueError(
                    f"Event count mismatch: '{key}' has {f_in[key].shape[0]} "
                    f"rows, expected {n_events}"
                )

        dropped = [k for k in f_in.keys() if k not in keep_layers and k not in NON_LAYER_KEYS]

        # Write under a .tmp name and only rename to the final name on success, so a
        # concurrent reader (or a second run against the same output) never sees a
        # half-written or truncated file at the real path.
        output_tmp = output_h5 + '.tmp'
        with h5py.File(output_tmp, 'w') as f_out:
            for key in list(keep_layers) + list(NON_LAYER_KEYS):
                f_in.copy(f_in[key], f_out, name=key)

        # Kept layer names must alphabetically precede 'energy'/'truth_kinematics'
        # (uppercase < lowercase in HDF5/h5py key order) -- downstream code that reads
        # list(f.keys())[:n_layers] relies on this. Fail loudly instead of writing a
        # silently-misordered file.
        with h5py.File(output_tmp, 'r') as f_check:
            out_keys = list(f_check.keys())
            assert out_keys[:len(keep_layers)] == sorted(keep_layers), (
                f"Kept layers are not alphabetically first in {output_h5}: {out_keys}"
            )

        output_h5 = with_event_count(output_h5, n_events)
        os.replace(output_tmp, output_h5)

    print(f"{input_h5} -> {output_h5}")
    print(f"  events: {n_events}")
    print(f"  kept ({len(keep_layers)}): {keep_layers}")
    print(f"  dropped ({len(dropped)}): {dropped}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Source flat shower h5 file')
    parser.add_argument('--output', required=True, help='Destination reduced-layer h5 file')
    parser.add_argument(
        '--layers', required=True,
        help="Comma-separated layer names, or a preset: 'L3' (EMB1,EMB2,EMB3), "
             "'L4' (EMB1,EMB2,EMB3,TileCal1), or 'L7' (all non-dead layers)"
    )
    args = parser.parse_args()

    keep_layers = resolve_layers(args.layers)
    filter_shower_layers(args.input, args.output, keep_layers)


if __name__ == '__main__':
    main()
