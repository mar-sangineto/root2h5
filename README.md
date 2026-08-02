Code developed by Ricardo César and Marina Sangineto

------------------------------------------------------------------------

This repo converts Lorenzetti calorimeter simulation output (ROOT) into
flat HDF5 datasets ready for ML training. It covers the full path from raw
ESD files to a trained-model-ready file:

  - `Process_Extract.py`      -> extracts + crops one production into HDF5
  - `join_simulations_faster.py` -> joins many productions/batches at once,
                                     splitting each into train/test
  - `filter_shower_layers.py` -> trims a joined file down to a chosen subset
                                  of calorimeter layers (e.g. EM-only)

It was built against the single-electron Lorenzetti production defined in
mc25_13TeV.SingleElectron.py:
https://github.com/mar-sangineto/lorenzetti/blob/master/examples/productions/mc25_13TeV.SingleElectron.py
— the detector geometry, layer names, and sampling IDs in `Process_Extract.py`
assume ESD output from that (or an equivalent) production.


1. ENVIRONMENT CONFIGURATION & HOW TO RUN
------------------------------------------------------------------------
The core extraction step is `Process_Extract.py`. It reads Lorenzetti ESD
`*.root` files directly and writes the final, cropped training HDF5 (and,
optionally, the full-grid master HDF5) in a single pass.

Command Line Execution:

    python3 Process_Extract.py --input_dir <path/to/step_2> --step 2000 \
        --output_dir . --mode train

    # also keep the full-grid Master_ESD.h5 alongside the training file:
    python3 Process_Extract.py --input_dir <path/to/step_2> --mode train+master

Arguments:

* `--input_dir` : One or more folders containing the `.root` ESD files
  (accepts multiple values, e.g. `--input_dir batch1/step_2 batch2/step_2`).
* `--step`      : Number of events per uproot chunk (default 2000).
* `--output_dir`: Destination folder for the generated files (default `.`).
* `--mode`      : `train` (only the final cropped `Shower_data_Electron.h5`)
  or `train+master` (also keeps the full-grid `Master_ESD.h5`).

To process several simulation batches at once instead of a single `--input_dir`,
use `join_simulations_faster.py` (section 4 below).


2. PIPELINE SCRIPT DESCRIPTIONS
------------------------------------------------------------------------

* `Process_Extract.py`:
  - Finds and naturally sorts all `.root` files in the input folder(s), skipping
    any that are empty/corrupt or missing the expected tree.
  - Iterates over events in fixed blocks (default `step_size = 2000`) using uproot
    to prevent memory overflows.
  - Maps sparse calorimeter cell entries into continuous 2D histograms (Eta x Phi)
    for the 17 training layers (18 layers total in `train+master` mode) based on
    real geometries.
  - Skips events where the truth particle falls outside the stable Region of
    Interest (ROI) safety margins.
  - Crops a uniform 0.8 x 0.8 window centered on the truth (eta, phi) per layer,
    zero-padding near detector boundaries so every layer has a fixed matrix size.
  - Writes `Shower_data_Electron.h5` incrementally, chunk by chunk (no separate
    aggregation pass), and exports `detector_geometry_config.json` with the final
    per-layer matrix dimensions. In `train+master` mode it also writes the
    full-grid, per-event `Master_ESD.h5`.


3. HDF5 FILE STRUCTURE & PURPOSE
------------------------------------------------------------------------
The pipeline deals with two primary HDF5 structures optimized for 
Machine Learning data exchange:

* Master_ESD.h5 (only produced with `--mode train+master`)
  - Purpose: Acts as a comprehensive intermediate repository. It holds 
    the full uncropped calorimeter cell maps.
  - Internal Layout:
           
	Master_ESD.h5
    ├── metadata/                  # Metadata Group
    │   ├── 0/                     # Layer 0 (Pre-Sampler)
    │   │   ├── eta_bins           # [Dataset] Eta bin edges
    │   │   └── phi_bins           # [Dataset] Phi bin edges
    │   └── 1/ 2/ ... 17/          # Same structure for the other layers (18 total)
    │ 
    └── events/                    # Events Group
    ├── 0/                     # Global Event ID
    │   ├── particles/         # Truth Particle Group
    │   │   ├── e              # [Dataset] Energy
    │   │   ├── eta            # [Dataset] Eta coordinate
    │   │   ├── phi            # [Dataset] Phi coordinate
    │   │   └── px, py, pz     # [Datasets] Linear momentum
    │   │
    │   └── layers/            # Layer Images Group
    │       ├── 0              # [2D Matrix Dataset] Compressed image of layer 0
    │       ├── 1              # [2D Matrix Dataset] Compressed image of layer 1
    │       └── ... 17         # Up to layer 17
    │
    ├── 1/                     # Next event...
    └── ...            	                 

* Shower_data_Electron.h5
  - Purpose: The clean, ready-to-use dataset engineered specifically 
    to feed CaloDREAM Convolutional Neural Networks (CNNs).
  - Internal Layout: (H = Height/Rows ; W = Width/Columns)
  
	Shower_data_Electron.h5
	├── energy/                  # [Dataset] Shape: (N_events, 1) -> Truth energy values (Target)
	├── truth_kinematics/        # [Dataset] Shape: (N_events, 2) -> Truth [eta, phi] coordinates
	│
	├── PSB/                     # [Dataset] Shape: (N_events, H_PSB, W_PSB) -> Pre-Sampler Barrel
	├── PSE/                     # [Dataset] Shape: (N_events, H_PSE, W_PSE) -> Pre-Sampler End-Cap
	│
	├── EMB1/                    # [Dataset] Shape: (N_events, H_EMB1, W_EMB1) -> Electromagnetic Barrel 1
	├── EMB2/                    # [Dataset] Shape: (N_events, H_EMB2, W_EMB2) -> Electromagnetic Barrel 2
	├── EMB3/                    # [Dataset] Shape: (N_events, H_EMB3, W_EMB3) -> Electromagnetic Barrel 3
	│
	├── TileCal1/                # [Dataset] Shape: (N_events, H_TC1, W_TC1) -> Hadronic Barrel 1
	├── TileCal2/                # [Dataset] Shape: (N_events, H_TC2, W_TC2) -> Hadronic Barrel 2
	├── TileCal3/                # [Dataset] Shape: (N_events, H_TC3, W_TC3) -> Hadronic Barrel 3
	│
	├── TileExt1/                # [Dataset] Shape: (N_events, H_TE1, W_TE1) -> Hadronic Extended Barrel 1
	├── TileExt2/                # [Dataset] Shape: (N_events, H_TE2, W_TE2) -> Hadronic Extended Barrel 2
	├── TileExt3/                # [Dataset] Shape: (N_events, H_TE3, W_TE3) -> Hadronic Extended Barrel 3
	│
	├── EMEC1/                   # [Dataset] Shape: (N_events, H_EC1, W_EC1) -> Electromagnetic End-Cap 1
	├── EMEC2/                   # [Dataset] Shape: (N_events, H_EC2, W_EC2) -> Electromagnetic End-Cap 2
	├── EMEC3/                   # [Dataset] Shape: (N_events, H_EC3, W_EC3) -> Electromagnetic End-Cap 3
	│
	├── HEC1/                    # [Dataset] Shape: (N_events, H_HEC1, W_HEC1) -> Hadronic End-Cap 1
	├── HEC2/                    # [Dataset] Shape: (N_events, H_HEC2, W_HEC2) -> Hadronic End-Cap 2
	└── HEC3/                    # [Dataset] Shape: (N_events, H_HEC3, W_HEC3) -> Hadronic End-Cap 3


4. JOINING MULTIPLE BATCHES (join_simulations_faster.py)
------------------------------------------------------------------------
When you have many independent simulation batches (each its own folder with a
`status.txt` and an ESD `step_N` subfolder), `join_simulations_faster.py`
discovers, groups, and processes them all in one call:

    python join_simulations_faster.py --output_dir /path/to/joined \
        [--base_dir <dir with one subfolder per batch>] [--limit N] \
        [--mode train|train+master] [--workers 4]

  - Discovers every subfolder under `--base_dir` with a `status.txt` and a
    non-empty ESD folder (via its own `find_esd_dir` helper), parsing each
    batch's eta/phi/energy range from `status.txt`.
  - Classifies batches into groups: fixed-point batches sharing the exact same
    (eta, phi) merge into a `fixed_etaX_phiY` group; everything else (any real
    eta/phi range) merges into a single `full_detector` group.
  - Runs `Process_Extract.py` once per group (in parallel, up to `--workers`
    groups at a time), using a separate Python interpreter that has
    uproot/awkward installed (`--python`, since those don't live in `.venv`).
  - Renames each group's output to `Shower_data_<tag>.h5` (plus
    `Master_ESD_<tag>.h5`/`detector_geometry_config_<tag>.json` in
    `train+master` mode) and cleans up the per-group working folder.
  - Splits each group 80/20 into `train_<tag>.h5` / `test_<tag>.h5`.
  - Runs a uniqueness check (dedups on layer-energy sums) and warns if fewer
    than 99% of events are unique — a sign of overlapping input batches.


5. FILTERING LAYERS (filter_shower_layers.py)
------------------------------------------------------------------------
`filter_shower_layers.py` takes an existing flat shower h5 (a `train_*`/`test_*`
file produced above) and writes a reduced copy keeping only a chosen subset of
layer datasets (plus `energy` and `truth_kinematics`):

    python filter_shower_layers.py --input train_fixed45kElectron.h5 \
        --output train_fixed45kElectron_L3.h5 --layers L3

  - `--layers` accepts a comma-separated list of layer names, or one of the
    presets:
    - `L3`: `EMB1, EMB2, EMB3` (EM-only)
    - `L4`: `EMB1, EMB2, EMB3, TileCal1` (EM + first hadronic leakage)
    - `L7`: `EMB1, EMB2, EMB3, PSB, TileCal1, TileCal2, TileCal3` (all
      non-dead layers — drops the 10 layers that are always empty:
      `EMEC1-3, HEC1-3, PSE, TileExt1-3`)
  - Validates that all requested layers exist and share the same event count
    as `energy`/`truth_kinematics` before writing.
  - Enforces that kept layer names sort alphabetically before `energy`/
    `truth_kinematics` in the output file's key order (some downstream code
    relies on `list(f.keys())[:n_layers]`), and fails loudly if not.


6. DATASET-SIZE STUDY (subsample_dataset.py / merge_unique_datasets.py)
------------------------------------------------------------------------
Together these build a ladder of dataset sizes from the same underlying events, for
studying the influence of training-set size on model quality.

* `subsample_dataset.py`: draws smaller, reproducible subsamples from an existing flat
  shower h5 (a `train_*`/`test_*` file, or any file with `energy`/`truth_kinematics`/
  layer datasets). Sampling is seeded (`--seed`, default 42) and *nested* -- every event
  kept at size N is also kept at any larger size M in the same run -- so growing N never
  swaps out events, and differences in downstream training are attributable to the added
  data rather than to a different sample. Use `--stratify_bins` to keep each subsample's
  truth-energy distribution close to the full file's (quantile-stratified nested
  sampling); default is 1 bin (plain nested shuffle).

      python subsample_dataset.py --input train_full_detector.h5 \
          --output_dir subsamples --sizes 1000 5000 20000 100000 --stratify_bins 10

  Writes `<input_basename>_n<size>.h5` per requested size, plus a `source_index` dataset
  recording the original event indices kept, for provenance.

* `merge_unique_datasets.py`: checks whether the events in one or more candidate h5
  files are actually new relative to an existing base dataset, using the same
  layer-energy-sum signature as `join_simulations_faster.py`'s uniqueness check.
  Duplicate events (already in the base, or repeated across `--new_files`) are dropped;
  if any unique events remain, writes base + unique-new as a bigger dataset -- useful for
  growing the top of the size ladder from freshly processed batches without accidentally
  re-adding events from overlapping simulation runs.

      python merge_unique_datasets.py --base train_full_detector.h5 \
          --new_files train_batch2.h5 train_batch3.h5 \
          --output train_full_detector_grown.h5


7. PACKAGE REQUIREMENTS
------------------------------------------------------------------------
Ensure you have the following third-party libraries installed in your 
Python environment (Python 3.8+ recommended):

  - uproot   : For blazing-fast ROOT file streaming without ROOT framework.
  - awkward  : For managing ragged/jagged physics structures.
  - numpy    : For multidimensional numerical operations and binning.
  - h5py     : For structured, compressed HDF5 binary file interfaces.

  Installation command:
  pip install uproot awkward numpy h5py

  *Note: Standard modules (os, subprocess, shutil, pathlib, json, 
   argparse, glob, re) are native to Python and require no installation.