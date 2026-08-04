========================================================================
                            PIPELINE README
========================================================================

1. ENVIRONMENT CONFIGURATION & HOW TO RUN
------------------------------------------------------------------------
To run the data processing pipeline, you must configure the directory paths inside the "run_pipeline.py" script. Open the file and modify 
the variables located within the 'if __name__ == "__main__":' block:

* RESULTS_DIR: 
  The path to the root folder that contains the "step_3" subdirectory holding your Lorenzetti ESD production files (*.ESD.root).
  Example: RESULTS_DIR = "~/Documentos/Simulacoes/Lorenzetti/Resultados"

* SCRIPTS_DIR: 
  The folder containing your analysis scripts: "run_pipeline.py", "Process_Showers_Multifiles.py", and "Convert_to_shower_data.py".
  Example: SCRIPTS_DIR = "~/Documentos/Simulacoes/Projetos/.../Teste"

* FINAL_OUTPUT_DIR: 
  The destination folder where you want to store the final consolidated HDF5 files ("Master_ESD.h5" and "Shower_data_Electron.h5").
  Example: FINAL_OUTPUT_DIR = "~/Documentos/Simulacoes/Projetos/.../Teste"

Command Line Execution:
Once the paths are configured, navigate to your script folder and run:

    python3 run_pipeline.py


2. PIPELINE SCRIPT DESCRIPTIONS
------------------------------------------------------------------------
The pipeline orchestrates three sequential steps automatically:

* Process_Showers_Multifiles.py (Step 1):
  - Automatically finds and sorts all .root files in the input folder.
  - Iterates over events in fixed blocks (default step_size = 2000) using uproot to prevent memory overflows.
  - Maps sparse calorimeter cell entries into continuous 2D histograms (Eta x Phi) for all 17 detector layers based on real geometries.
  - Skips events where the truth particle falls outside the stable Region of Interest (ROI) safety margins.
  - Merges the temporary chunk files into a single "Master_ESD.h5".

* Convert_to_shower_data.py (Step 2):
  - Reads the aggregated "Master_ESD.h5" file.
  - Finds the exact (eta, phi) coordinate of the truth particle.
  - Crops a uniform window of 0.8 x 0.8 centered precisely on the truth coordinates across all 17 calorimeter layers.
  - Handles edge-cases near detector boundaries using zero-padding to ensure a uniform matrix size per layer.
  - Exports a "detector_geometry_config.json" logging the final matrix dimensions and generates "Shower_data_Electron.h5".

* Workspace Organization & Cleanup (Step 3 in run_pipeline.py):
  - Relocates the heavy outputs to your designated FINAL_OUTPUT_DIR.
  - Completely sweeps out intermediate files (showers_*_to_*.h5), leaving a clean project directory.


3. HDF5 FILE STRUCTURE & PURPOSE
------------------------------------------------------------------------
The pipeline deals with two primary HDF5 structures optimized for 
Machine Learning data exchange:

* Master_ESD.h5
  - Purpose: Acts as a comprehensive intermediate repository. It holds 
    the full uncropped calorimeter cell maps.
  - Internal Layout:
           
	Master_ESD.h5
    ├── metadata/                  # Metadata Group
    │   ├── 0/                     # Layer 0 (Pre-Sampler)
    │   │   ├── eta_bins           # [Dataset] Eta bin edges
    │   │   └── phi_bins           # [Dataset] Phi bin edges
    │   └── 1/ 2/ ... 16/          # Same structure for the other layers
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
    │       └── ... 16         # Up to layer 16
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


4. PACKAGE REQUIREMENTS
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
========================================================================








