"""
Converts the output of a vit4hep shape model back into an ESD-like ROOT file.

A shape model is trained on `Shower_data_Electron.h5` (see Process_Extract.py /
README.md) and predicts the same thing: per-layer, truth-centered, cropped
calorimeter shower images. This script undoes that cropping -- it places each
predicted layer image back onto the real detector eta/phi grid (using the same
geometry and crop-placement rule as Process_Extract.py) and turns every non-zero
pixel into a calorimeter cell -- so the result has the same shape as a digitization
ESD: a flat list of cells (energy, eta, phi, sampling) plus one truth particle per
event, stored in a ROOT TTree with the same branch names Process_Extract.py reads.

The output is a drop-in ESD replacement: it can be fed straight back into
Process_Extract.py (e.g. to sanity-check a model against the real pipeline).

Usage:
    python Convert_Shape_to_ESD.py --input model_predictions.h5 \
        --output Predicted_ESD.root

    # only keep pixels with |energy| above some noise floor:
    python Convert_Shape_to_ESD.py --input model_predictions.h5 \
        --output Predicted_ESD.root --min_energy 1.0
"""
import argparse

import awkward as ak
import h5py
import numpy as np
import uproot

from Process_Extract import (
    ALL_SAMPLINGS, CONTAINER_NAME, DESCRIPTOR_NAME, LAYER_MAPPING,
    PARTICLE_E_KEY, PARTICLE_ETA_KEY, PARTICLE_PHI_KEY,
    PARTICLE_PX_KEY, PARTICLE_PY_KEY, PARTICLE_PZ_KEY,
    TREE_NAME, crop_origin, crop_shape, get_bins,
)

NON_LAYER_KEYS = ('energy', 'truth_kinematics')

CELL_E_BRANCH = f'{CONTAINER_NAME}/{CONTAINER_NAME}.e'
CELL_ETA_BRANCH = f'{CONTAINER_NAME}/{CONTAINER_NAME}.eta'
CELL_PHI_BRANCH = f'{CONTAINER_NAME}/{CONTAINER_NAME}.phi'
CELL_SAMPLING_BRANCH = f'{DESCRIPTOR_NAME}/{DESCRIPTOR_NAME}.sampling'
BRANCH_TYPES = {
    CELL_E_BRANCH: 'var * float32',
    CELL_ETA_BRANCH: 'var * float32',
    CELL_PHI_BRANCH: 'var * float32',
    CELL_SAMPLING_BRANCH: 'var * int32',
    PARTICLE_ETA_KEY: 'var * float32',
    PARTICLE_PHI_KEY: 'var * float32',
    PARTICLE_E_KEY: 'var * float32',
    PARTICLE_PX_KEY: 'var * float32',
    PARTICLE_PY_KEY: 'var * float32',
    PARTICLE_PZ_KEY: 'var * float32',
}


def truth_momentum(e, eta, phi):
    """px, py, pz for a single (assumed massless) truth particle -- Shower_data_Electron.h5
    only stores (energy, eta, phi), so the momentum components consumed by
    Process_Extract.py's TruthParticleContainer_Particles fields have to be rebuilt."""
    pt = e / np.cosh(eta)
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    return px, py, pz


def image_to_cells(img, layer, eta_edges, phi_edges, truth_eta, truth_phi, min_energy):
    """Un-crops one event's predicted layer image and turns surviving pixels into cells."""
    n_eta = len(eta_edges) - 1
    n_phi = len(phi_edges) - 1
    y0, x0 = crop_origin(eta_edges, phi_edges, truth_eta, truth_phi, img.shape, (n_eta, n_phi))

    rows, cols = np.nonzero(np.abs(img) > min_energy)
    abs_rows = y0 + rows
    abs_cols = x0 + cols
    # Rows/cols beyond the real grid are always zero-padding (Process_Extract.py never
    # writes real energy there), but guard anyway since target_shape can exceed img_shape
    # near detector edges.
    in_bounds = (abs_rows < n_eta) & (abs_cols < n_phi)
    abs_rows, abs_cols = abs_rows[in_bounds], abs_cols[in_bounds]
    energies = img[rows[in_bounds], cols[in_bounds]].astype(np.float32)

    eta_c = 0.5 * (eta_edges[abs_rows] + eta_edges[abs_rows + 1])
    phi_c = 0.5 * (phi_edges[abs_cols] + phi_edges[abs_cols + 1])
    sampling = np.full(energies.shape, layer, dtype=np.int32)
    return energies, eta_c.astype(np.float32), phi_c.astype(np.float32), sampling


def convert_chunk(f_in, start, stop, layers, layer_bins, min_energy):
    energy = f_in['energy'][start:stop, 0]
    kinematics = f_in['truth_kinematics'][start:stop]
    layer_images = {layer: f_in[LAYER_MAPPING[layer]][start:stop] for layer in layers}

    cell_e, cell_eta, cell_phi, cell_sampling = [], [], [], []
    part_eta, part_phi, part_e, part_px, part_py, part_pz = [], [], [], [], [], []

    for i in range(stop - start):
        truth_eta, truth_phi = float(kinematics[i, 0]), float(kinematics[i, 1])
        truth_e = float(energy[i])

        e_list, eta_list, phi_list, samp_list = [], [], [], []
        for layer in layers:
            eta_edges, phi_edges = layer_bins[layer]
            e, eta, phi, samp = image_to_cells(
                layer_images[layer][i], layer, eta_edges, phi_edges,
                truth_eta, truth_phi, min_energy)
            e_list.append(e); eta_list.append(eta); phi_list.append(phi); samp_list.append(samp)

        cell_e.append(np.concatenate(e_list).tolist())
        cell_eta.append(np.concatenate(eta_list).tolist())
        cell_phi.append(np.concatenate(phi_list).tolist())
        cell_sampling.append(np.concatenate(samp_list).tolist())

        px, py, pz = truth_momentum(truth_e, truth_eta, truth_phi)
        part_eta.append([truth_eta]); part_phi.append([truth_phi]); part_e.append([truth_e])
        part_px.append([px]); part_py.append([py]); part_pz.append([pz])

    return {
        CELL_E_BRANCH: ak.Array(cell_e),
        CELL_ETA_BRANCH: ak.Array(cell_eta),
        CELL_PHI_BRANCH: ak.Array(cell_phi),
        CELL_SAMPLING_BRANCH: ak.Array(cell_sampling),
        PARTICLE_ETA_KEY: ak.Array(part_eta),
        PARTICLE_PHI_KEY: ak.Array(part_phi),
        PARTICLE_E_KEY: ak.Array(part_e),
        PARTICLE_PX_KEY: ak.Array(part_px),
        PARTICLE_PY_KEY: ak.Array(part_py),
        PARTICLE_PZ_KEY: ak.Array(part_pz),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', required=True,
                         help='Shape model output h5, in the Shower_data_Electron.h5 layout '
                              '(energy, truth_kinematics, one dataset per predicted layer)')
    parser.add_argument('--output', required=True, help='Destination ESD-like .root file')
    parser.add_argument('--step', type=int, default=2000, help='Events per write chunk')
    parser.add_argument('--min_energy', type=float, default=0.0,
                         help='Pixels with |energy| <= this are dropped (not written as cells)')
    args = parser.parse_args()

    name_to_layer = {name: layer for layer, name in LAYER_MAPPING.items()}

    with h5py.File(args.input, 'r') as f_in:
        layers = sorted(name_to_layer[k] for k in f_in.keys() if k not in NON_LAYER_KEYS)
        if not layers:
            raise ValueError(f"No known layer datasets found in {args.input}")
        n_events = f_in['energy'].shape[0]

        layer_bins = {layer: get_bins(layer) for layer in ALL_SAMPLINGS}
        # Sanity check: the input layer images must match the geometry-derived crop shape
        # for that layer, otherwise the un-crop placement (crop_origin) would be wrong.
        for layer in layers:
            expected = crop_shape(*layer_bins[layer])
            actual = f_in[LAYER_MAPPING[layer]].shape[1:]
            if tuple(actual) != expected:
                raise ValueError(
                    f"Layer '{LAYER_MAPPING[layer]}' has shape {actual}, expected {expected} "
                    f"from detector geometry -- input does not match Process_Extract.py's layout")

        with uproot.recreate(args.output) as f_out:
            f_out.mktree(TREE_NAME.split(';')[0], BRANCH_TYPES)
            tree = f_out[TREE_NAME.split(';')[0]]

            written = 0
            for start in range(0, n_events, args.step):
                stop = min(start + args.step, n_events)
                chunk = convert_chunk(f_in, start, stop, layers, layer_bins, args.min_energy)
                tree.extend(chunk)
                written += stop - start
                print(f"Wrote events [{start}, {stop}) -- total {written}/{n_events}", end='\r')

    print(f"\nDone. {n_events} events written to {args.output}")


if __name__ == '__main__':
    main()
