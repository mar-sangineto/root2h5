# Code created by Ricardo César and Marina Sangineto

import argparse
import glob
import json
import os
import re
import sys

import awkward as ak
import h5py
import numpy as np
import uproot

####################################################################
# Usage:
#   python Process_Extract_Hits.py --input_dir batch1/step_1 batch2/step_1 --step 2000 \
#       --output_dir . --mode train            # only the final training h5
#   python Process_Extract_Hits.py ... --mode train+master   # also keep the full-grid Master_HIT.h5
#
# Same pipeline as Process_Extract.py, but reads Lorenzetti's step_1 HIT files
# (CaloHitContainer_Hits) instead of step_2 ESD files (CaloCellContainer_Cells).
# Unlike the cell container, the hit container carries its own 'sampling' field,
# so there is no separate detector-descriptor container to join against, and the
# per-hit energy field is 'edep' rather than 'e'.
####################################################################

TREE_NAME = 'CollectionTree;1'
CONTAINER_NAME = 'CaloHitContainer_Hits'

ALL_SAMPLINGS = list(range(0, 18))   # ported verbatim from Process_Extract.py
TRAIN_LAYERS = list(range(17))       # the 17 layers Convert_to_shower_data.py/LAYER_MAPPING knows about
ENERGY_THRESHOLD = 0.0               # hit 'edep' is >= 0 (no cell-style sentinel value); dropping the
                                      # zero-energy hits (the vast majority) is a pure perf win since
                                      # they contribute zero weight to the histogram either way.
h = 0.2
GLOBAL_ETA_MIN, GLOBAL_ETA_MAX = -2.5, 2.5
GLOBAL_PHI_MIN, GLOBAL_PHI_MAX = -np.pi, np.pi
CROP_WINDOW_SIZE = 0.8

LAYER_MAPPING = {
    0: 'PSB', 1: 'PSE', 2: 'EMB1', 3: 'EMB2', 4: 'EMB3',
    5: 'TileCal1', 6: 'TileCal2', 7: 'TileCal3',
    8: 'TileExt1', 9: 'TileExt2', 10: 'TileExt3',
    11: 'EMEC1', 12: 'EMEC2', 13: 'EMEC3',
    14: 'HEC1', 15: 'HEC2', 16: 'HEC3',
}

# Detailed configuration per layer based on the absolute value of eta:
#   (abs_eta_min, abs_eta_max, d_eta, d_phi)
# Ported verbatim from Process_Extract.py.
LAYER_CONFIGS = {
    0:  [(0.0, 1.58, 0.025, 0.1)],
    1:  [(0.0, 1.80, 0.025, 0.1)],
    2:  [(0.0, 1.55, 0.003125, 0.1)],
    3:  [(0.0, 1.50, 0.025, 0.025)],
    4:  [(0.0, 1.58, 0.05, 0.01)],
    5:  [(0.0, 1.09, 0.1, 0.1)],
    6:  [(0.0, 1.09, 0.1, 0.1)],
    7:  [
        (0.0, 0.10, 0.1, 0.1),
        (0.1, 0.70, 0.2, 0.1),
    ],
    8:  [(0.94, 1.77, 0.1, 0.1)],
    9:  [(0.85, 1.41, 0.1, 0.1)],
    10: [(0.85, 1.41, 0.2, 0.1)],
    11: [
        (1.37, 1.80, 0.003, 0.1),
        (1.80, 2.00, 0.025, 0.1),
        (2.00, 2.37, 0.006, 0.1),
        (2.37, 3.20, 0.100, 0.1),
    ],
    12: [
        (1.35, 2.50, 0.025, 0.025),
        (2.50, 3.20, 0.1, 0.1),
    ],
    13: [
        (1.35, 2.5, 0.05, 0.025),
        (2.5, 3.20, 0.1, 0.1),
    ],
    14: [
        (1.5, 2.5, 0.1, 0.1),
        (2.5, 3.20, 0.2, 0.2),
    ],
    15: [
        (1.5, 2.5, 0.1, 0.1),
        (2.5, 3.20, 0.2, 0.2),
    ],
    16: [
        (1.5, 2.5, 0.1, 0.1),
        (2.5, 3.20, 0.2, 0.2),
    ],
    'DEFAULT': [(0.0, 2.5, 0.025, 0.025)],
}

PARTICLE_ETA_KEY = 'TruthParticleContainer_Particles/TruthParticleContainer_Particles.eta'
PARTICLE_PHI_KEY = 'TruthParticleContainer_Particles/TruthParticleContainer_Particles.phi'
PARTICLE_E_KEY   = 'TruthParticleContainer_Particles/TruthParticleContainer_Particles.e'
PARTICLE_PX_KEY  = 'TruthParticleContainer_Particles/TruthParticleContainer_Particles.px'
PARTICLE_PY_KEY  = 'TruthParticleContainer_Particles/TruthParticleContainer_Particles.py'
PARTICLE_PZ_KEY  = 'TruthParticleContainer_Particles/TruthParticleContainer_Particles.pz'


def get_bins(sampling):
    """Bin edges for Eta and Phi, supporting variable granularities. Ported verbatim."""
    regions = LAYER_CONFIGS.get(sampling, LAYER_CONFIGS['DEFAULT'])

    eta_edges = []
    phi_d = regions[0][3]

    for eta_min, eta_max, d_eta, d_phi in regions:
        n_bins = int(round((eta_max - eta_min) / d_eta))
        pos_edges = np.linspace(eta_min, eta_max, n_bins + 1)
        neg_edges = np.linspace(-eta_max, -eta_min, n_bins + 1)
        eta_edges.extend(pos_edges)
        eta_edges.extend(neg_edges)

    eta_edges = np.unique(np.round(eta_edges, decimals=5))

    phi_min, phi_max = -np.pi, np.pi
    n_bins_phi = int(round((phi_max - phi_min) / phi_d))
    phi_edges = np.linspace(phi_min, phi_max, n_bins_phi + 1)

    return eta_edges, phi_edges


def crop_shape(eta_edges, phi_edges, window_size=CROP_WINDOW_SIZE):
    """The (th, tw) crop shape depends only on bin geometry, not on the event -- so it is
    the same for every event in a layer and can be precomputed once."""
    n_eta = len(eta_edges) - 1
    n_phi = len(phi_edges) - 1
    bin_size_eta = (eta_edges[-1] - eta_edges[0]) / n_eta
    bin_size_phi = (phi_edges[-1] - phi_edges[0]) / n_phi
    th = int(np.round(window_size / bin_size_eta))
    tw = int(np.round(window_size / bin_size_phi))
    return th, tw


def crop_around_truth(img, eta_bins, phi_bins, truth_eta, truth_phi, target_shape):
    """Crops the image centering on the truth particle's (eta, phi)."""
    eta_idx = int(np.digitize(truth_eta, eta_bins) - 1)
    phi_idx = int(np.digitize(truth_phi, phi_bins) - 1)

    img_h, img_w = img.shape
    eta_idx = max(0, min(img_h - 1, eta_idx))
    phi_idx = max(0, min(img_w - 1, phi_idx))

    th, tw = target_shape

    y_start = max(0, eta_idx - th // 2)
    x_start = max(0, phi_idx - tw // 2)
    y_end = min(img_h, y_start + th)
    x_end = min(img_w, x_start + tw)

    if y_end == img_h: y_start = max(0, img_h - th)
    if x_end == img_w: x_start = max(0, img_w - tw)

    crop = img[y_start:y_end, x_start:x_end]

    final_img = np.zeros(target_shape, dtype=np.float32)
    ch, cw = crop.shape
    final_img[:ch, :cw] = crop
    return final_img


def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]


def with_event_count(path, n_events):
    """Stamps the actual event count into a filename ('foo.h5' -> 'foo_12345events.h5'),
    since that count isn't known until the run finishes and otherwise has to be tracked
    by hand across every downstream file this pipeline produces."""
    base, ext = os.path.splitext(path)
    return f"{base}_{n_events}events{ext}"


def _bin_and_validate(x, edges):
    """np.digitize against the interior edges only, so the result is always in [0, n_bins-1]
    and matches np.histogram2d's convention (last bin closed on both ends). Validity (whether
    x actually falls in [edges[0], edges[-1]]) is checked explicitly."""
    idx = np.digitize(x, edges[1:-1])
    valid = (x >= edges[0]) & (x <= edges[-1])
    return idx, valid


def compute_layer_histograms(chunk, layers, layer_bins):
    """Vectorized replacement for the per-event np.histogram2d loop: one np.bincount call per
    layer for the whole chunk, instead of one np.histogram2d call per event per layer.
    Unlike the cell version, sampling/eta/phi/edep all live on CaloHitContainer_Hits itself --
    no separate descriptor container to index against."""
    n_events = len(chunk)
    # .edep is doubly-jagged: per hit, 25 bunch-crossing time samples (bcid_start..bcid_end).
    # Sum across the time axis to get one deposited-energy scalar per hit, matching eta/phi.
    e_all = ak.sum(chunk[f'{CONTAINER_NAME}/{CONTAINER_NAME}.edep'], axis=-1)
    eta_all = chunk[f'{CONTAINER_NAME}/{CONTAINER_NAME}.eta']
    phi_all = chunk[f'{CONTAINER_NAME}/{CONTAINER_NAME}.phi']
    samp_all = chunk[f'{CONTAINER_NAME}/{CONTAINER_NAME}.sampling']

    energy_mask = e_all > ENERGY_THRESHOLD

    result = {}
    for layer in layers:
        eta_edges, phi_edges = layer_bins[layer]
        n_eta = len(eta_edges) - 1
        n_phi = len(phi_edges) - 1

        layer_mask = (samp_all == layer) & energy_mask
        counts = ak.to_numpy(ak.num(eta_all[layer_mask]))

        if counts.sum() == 0:
            result[layer] = np.zeros((n_events, n_eta, n_phi), dtype=np.float32)
            continue

        eta_flat = ak.to_numpy(ak.flatten(eta_all[layer_mask]))
        phi_flat = ak.to_numpy(ak.flatten(phi_all[layer_mask]))
        e_flat = ak.to_numpy(ak.flatten(e_all[layer_mask]))
        event_idx = np.repeat(np.arange(n_events), counts)

        eta_bin, eta_valid = _bin_and_validate(eta_flat, eta_edges)
        phi_bin, phi_valid = _bin_and_validate(phi_flat, phi_edges)
        valid = eta_valid & phi_valid

        flat_idx = (event_idx[valid] * n_eta + eta_bin[valid]) * n_phi + phi_bin[valid]
        hist_flat = np.bincount(flat_idx, weights=e_flat[valid], minlength=n_events * n_eta * n_phi)
        result[layer] = hist_flat.reshape(n_events, n_eta, n_phi).astype(np.float32)

    return result


class TrainWriter:
    """Writes the final flat, cropped training h5 directly -- resizable datasets appended
    per chunk, so there is no separate crop/reformat pass over a Master_HIT.h5 afterwards."""

    def __init__(self, path, layer_crop_shapes):
        self.f = h5py.File(path, 'w')
        self.n = 0
        self.energy_ds = self.f.create_dataset(
            'energy', shape=(0, 1), maxshape=(None, 1), chunks=(2048, 1), dtype='f4')
        self.kin_ds = self.f.create_dataset(
            'truth_kinematics', shape=(0, 2), maxshape=(None, 2), chunks=(2048, 2), dtype='f4')
        self.layer_ds = {}
        for layer in TRAIN_LAYERS:
            th, tw = layer_crop_shapes[layer]
            name = LAYER_MAPPING[layer]
            self.layer_ds[layer] = self.f.create_dataset(
                name, shape=(0, th, tw), maxshape=(None, th, tw),
                chunks=(min(256, max(1, 2048 // max(th * tw, 1))), th, tw),
                dtype='f4', compression='lzf')

    def append(self, energies, kinematics, layer_arrays):
        k = energies.shape[0]
        new_n = self.n + k
        self.energy_ds.resize((new_n, 1))
        self.energy_ds[self.n:new_n] = energies
        self.kin_ds.resize((new_n, 2))
        self.kin_ds[self.n:new_n] = kinematics
        for layer, arr in layer_arrays.items():
            ds = self.layer_ds[layer]
            ds.resize((new_n,) + ds.shape[1:])
            ds[self.n:new_n] = arr
        self.n = new_n

    def close(self):
        self.f.close()


class MasterWriter:
    """Same per-event-group schema as the cell pipeline's Master_ESD.h5 (for analysis
    compatibility), but opened once per group and written directly, chunk by chunk."""

    def __init__(self, path, layer_bins):
        self.f = h5py.File(path, 'w')
        meta_group = self.f.create_group('metadata')
        for layer in ALL_SAMPLINGS:
            eta_edges, phi_edges = layer_bins[layer]
            l_meta = meta_group.create_group(str(layer))
            l_meta.create_dataset('eta_bins', data=eta_edges)
            l_meta.create_dataset('phi_bins', data=phi_edges)
        self.events_group = self.f.create_group('events')

    def write_event(self, global_idx, particles, layer_hists):
        evt_grp = self.events_group.create_group(str(global_idx))
        part_g = evt_grp.create_group('particles')
        for key, val in particles.items():
            part_g.create_dataset(key, data=val)
        layers_g = evt_grp.create_group('layers')
        for layer, hist in layer_hists.items():
            layers_g.create_dataset(str(layer), data=hist, compression='lzf')

    def close(self):
        self.f.close()


def process_chunk(chunk, start_idx, layer_bins, layer_crop_shapes, mode, train_writer, master_writer):
    n_events = len(chunk)

    p_eta_all = chunk[PARTICLE_ETA_KEY]
    p_phi_all = chunk[PARTICLE_PHI_KEY]
    p_e_all = chunk[PARTICLE_E_KEY]
    p_px_all = chunk[PARTICLE_PX_KEY]
    p_py_all = chunk[PARTICLE_PY_KEY]
    p_pz_all = chunk[PARTICLE_PZ_KEY]

    master_layers = ALL_SAMPLINGS if mode == 'train+master' else TRAIN_LAYERS
    hist_by_layer = compute_layer_histograms(chunk, master_layers, layer_bins)

    valid_local_idx = []
    truth_eta_list = []
    truth_phi_list = []
    truth_e_list = []
    kept_particles = []

    for i in range(n_events):
        p_eta = ak.to_numpy(p_eta_all[i])
        p_phi = ak.to_numpy(p_phi_all[i])
        mask = (p_eta >= GLOBAL_ETA_MIN + h) & (p_eta <= GLOBAL_ETA_MAX - h) & \
               (p_phi >= GLOBAL_PHI_MIN + h) & (p_phi <= GLOBAL_PHI_MAX - h)

        if not np.any(mask):
            continue

        eta_sel = p_eta[mask]
        phi_sel = p_phi[mask]
        e_sel = ak.to_numpy(p_e_all[i])[mask]

        valid_local_idx.append(i)
        truth_eta_list.append(float(eta_sel[0]))
        truth_phi_list.append(float(phi_sel[0]))
        truth_e_list.append(float(e_sel[0]))

        if mode == 'train+master':
            px_sel = ak.to_numpy(p_px_all[i])[mask]
            py_sel = ak.to_numpy(p_py_all[i])[mask]
            pz_sel = ak.to_numpy(p_pz_all[i])[mask]
            kept_particles.append({
                'eta': eta_sel, 'phi': phi_sel, 'e': e_sel,
                'px': px_sel, 'py': py_sel, 'pz': pz_sel,
            })

    if not valid_local_idx:
        return 0

    k = len(valid_local_idx)
    energies = np.asarray(truth_e_list, dtype=np.float32).reshape(k, 1)
    kinematics = np.stack([truth_eta_list, truth_phi_list], axis=1).astype(np.float32)

    layer_arrays = {}
    for layer in TRAIN_LAYERS:
        eta_edges, phi_edges = layer_bins[layer]
        target_shape = layer_crop_shapes[layer]
        full = hist_by_layer[layer]
        cropped = np.zeros((k,) + target_shape, dtype=np.float32)
        for j, local_i in enumerate(valid_local_idx):
            cropped[j] = crop_around_truth(
                full[local_i], eta_edges, phi_edges,
                truth_eta_list[j], truth_phi_list[j], target_shape)
        layer_arrays[layer] = cropped

    train_writer.append(energies, kinematics, layer_arrays)

    if mode == 'train+master':
        for j, local_i in enumerate(valid_local_idx):
            global_idx = start_idx + local_i
            layer_hists = {layer: hist_by_layer[layer][local_i] for layer in ALL_SAMPLINGS}
            master_writer.write_event(global_idx, kept_particles[j], layer_hists)

    return k


def find_root_files(input_dirs):
    root_files = []
    for input_dir in input_dirs:
        search_path = os.path.join(os.path.expanduser(input_dir), '*.root')
        root_files.extend(glob.glob(search_path))
    root_files.sort(key=natural_sort_key)
    return root_files


def validate_files(root_files):
    """A single empty/corrupt file would otherwise abort the whole uproot.iterate() call."""
    valid_files, skipped_files = [], []
    for f in root_files:
        try:
            with uproot.open(f) as rf:
                if TREE_NAME.split(';')[0] in rf:
                    valid_files.append(f)
                else:
                    skipped_files.append((f, 'missing tree ' + TREE_NAME))
        except Exception as e:
            skipped_files.append((f, str(e)))

    if skipped_files:
        print(f"\n[WARNING] Skipping {len(skipped_files)} invalid/empty .root file(s):")
        for f, reason in skipped_files:
            print(f"  - {os.path.basename(f)}: {reason}")

    return valid_files


def main():
    parser = argparse.ArgumentParser(description="Fast ROOT (HIT) -> HDF5 calorimeter shower extractor")
    parser.add_argument('--input_dir', type=str, nargs='+', default=['Resultados/step_1'])
    parser.add_argument('--step', type=int, default=2000, help='Events per uproot chunk')
    parser.add_argument('--output_dir', type=str, default='.')
    parser.add_argument('--train_h5', type=str, default='Hit_data_Electron.h5')
    parser.add_argument('--master_h5', type=str, default='Master_HIT.h5')
    parser.add_argument('--config_json', type=str, default='detector_geometry_config_hits.json')
    parser.add_argument('--mode', choices=['train', 'train+master'], default='train',
                         help="'train': only the final cropped training h5. "
                              "'train+master': also keep the full-grid per-event master h5.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    root_files = find_root_files(args.input_dir)
    if not root_files:
        print(f"[ERROR] No .root files found in: {args.input_dir}")
        sys.exit(1)

    print(f"Found {len(root_files)} files to process.")
    valid_files = validate_files(root_files)
    if not valid_files:
        print("[ERROR] No valid .root files remain after validation.")
        sys.exit(1)

    files_with_tree = [f"{f}:{TREE_NAME}" for f in valid_files]
    FIELDS = [
        f'{CONTAINER_NAME}/{CONTAINER_NAME}.edep',
        f'{CONTAINER_NAME}/{CONTAINER_NAME}.eta',
        f'{CONTAINER_NAME}/{CONTAINER_NAME}.phi',
        f'{CONTAINER_NAME}/{CONTAINER_NAME}.sampling',
        PARTICLE_ETA_KEY, PARTICLE_PHI_KEY, PARTICLE_E_KEY,
        PARTICLE_PX_KEY, PARTICLE_PY_KEY, PARTICLE_PZ_KEY,
    ]

    # Bin edges and crop shapes are static (geometry-only) -- compute once, reuse everywhere.
    layer_bins = {layer: get_bins(layer) for layer in ALL_SAMPLINGS}
    layer_crop_shapes = {layer: crop_shape(*layer_bins[layer]) for layer in TRAIN_LAYERS}

    config_json_path = os.path.join(args.output_dir, args.config_json)
    with open(config_json_path, 'w') as jf:
        json.dump({LAYER_MAPPING[l]: list(layer_crop_shapes[l]) for l in TRAIN_LAYERS}, jf, indent=4)
    print(f"Detector geometry config written to: {config_json_path}")

    # Write under a .tmp name and only rename to the final name on success, so a
    # concurrent reader (or a second run against the same output) never sees a
    # half-written or truncated file at the real path, and a failed/killed run
    # never leaves a corrupt file sitting at the real path either.
    train_path = os.path.join(args.output_dir, args.train_h5)
    train_tmp_path = train_path + '.tmp'
    train_writer = TrainWriter(train_tmp_path, layer_crop_shapes)
    master_writer = None
    master_path = master_tmp_path = None
    if args.mode == 'train+master':
        master_path = os.path.join(args.output_dir, args.master_h5)
        master_tmp_path = master_path + '.tmp'
        master_writer = MasterWriter(master_tmp_path, layer_bins)

    current_start = 0
    total_kept = 0
    try:
        for chunk_array in uproot.iterate(files_with_tree, expressions=FIELDS,
                                           step_size=args.step, library='ak'):
            chunk_len = len(chunk_array)
            kept = process_chunk(chunk_array, current_start, layer_bins, layer_crop_shapes,
                                  args.mode, train_writer, master_writer)
            total_kept += kept
            print(f"Processed events [{current_start}, {current_start + chunk_len}) "
                  f"-- kept {kept} (total kept: {total_kept})", end='\r')
            current_start += chunk_len
    finally:
        train_writer.close()
        if master_writer is not None:
            master_writer.close()

    train_path = with_event_count(train_path, total_kept)
    os.replace(train_tmp_path, train_path)
    if master_tmp_path is not None:
        master_path = with_event_count(master_path, total_kept)
        os.replace(master_tmp_path, master_path)

    print(f"\nDone. {total_kept} events written to {train_path}"
          + (f" and {master_path}" if args.mode == 'train+master' else ''))


if __name__ == '__main__':
    main()
