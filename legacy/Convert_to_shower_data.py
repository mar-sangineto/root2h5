# Code created by Ricardo

import h5py
import numpy as np
import json

# Mapping dictionary for all 17 calorimeter layers
LAYER_MAPPING = {
    0: 'PSB',
    1: 'PSE',
    2: 'EMB1',
    3: 'EMB2',
    4: 'EMB3',
    5: 'TileCal1',
    6: 'TileCal2',
    7: 'TileCal3',
    8: 'TileExt1',
    9: 'TileExt2',
    10: 'TileExt3',
    11: 'EMEC1',
    12: 'EMEC2',
    13: 'EMEC3',
    14: 'HEC1',
    15: 'HEC2',
    16: 'HEC3'
}

def crop_around_truth(img, eta_bins, phi_bins, truth_eta, truth_phi, window_size=0.8):
    """
    Crops the image centering on the (eta, phi) position of the truth particle.
    Dynamically calculates the number of bins needed to cover a region of (window_size x window_size).
    """
    # 1. Find the bin index closest to the continuous truth particle coordinates
    eta_idx = int(np.digitize(truth_eta, eta_bins) - 1)
    phi_idx = int(np.digitize(truth_phi, phi_bins) - 1)
    
    # Ensure indices stay within matrix boundaries
    h, w = img.shape
    eta_idx = max(0, min(h - 1, eta_idx))
    phi_idx = max(0, min(w - 1, phi_idx))
    
    # 2. Compute average bin resolution (size) in eta and phi for this layer
    bin_size_eta = (eta_bins[-1] - eta_bins[0]) / h
    bin_size_phi = (phi_bins[-1] - phi_bins[0]) / w
    
    # 3. Determine how many bins correspond to the window size (e.g., 0.8)
    th = int(np.round(window_size / bin_size_eta))
    tw = int(np.round(window_size / bin_size_phi))
    
    # 4. Define initial bounding box coordinates (centered on the truth bin)
    y_start = max(0, eta_idx - th // 2)
    x_start = max(0, phi_idx - tw // 2)
    y_end = min(h, y_start + th)
    x_end = min(w, x_start + tw)
    
    # Adjust bounding box if hitting upper boundaries to preserve desired window size
    if y_end == h: y_start = max(0, h - th)
    if x_end == w: x_start = max(0, w - tw)
    
    # 5. Extract cropped region
    crop = img[y_start:y_end, x_start:x_end]
    
    # 6. Initialize final target matrix and inject crop (handles edge case zero-padding)
    target_shape = (th, tw)
    final_img = np.zeros(target_shape, dtype='f4')
    ch, cw = crop.shape
    final_img[:ch, :cw] = crop
    
    return final_img, target_shape

def generate_final_h5(input_h5, output_h5, config_json):
    with h5py.File(input_h5, 'r') as f_in:
        # Load metadata bins for all 17 layers to optimize read speeds
        metadata = f_in['metadata']
        meta_bins = {}
        for layer_idx in range(17):
            meta_bins[layer_idx] = (
                metadata[f"{layer_idx}/eta_bins"][:], 
                metadata[f"{layer_idx}/phi_bins"][:]
            )
        
        events = f_in['events']
        event_ids = sorted(events.keys(), key=lambda x: int(x))
        n_events = len(event_ids)
        
        print(f"Reading {n_events} events from file...")
        
        # Dry-run with the first event to dynamically define shape sizes for each of the 17 layers
        first_event = events[event_ids[0]]
        first_eta = first_event['particles/eta'][0]
        first_phi = first_event['particles/phi'][0]
        
        dynamic_shapes = {}
        json_geometry_log = {} # Structure to save into JSON file
        
        print("Calculating matrix dimensions for a 0.8x0.8 window across layers:")
        for layer_idx in range(17):
            layer_name = LAYER_MAPPING[layer_idx]
            img_data = first_event[f'layers/{layer_idx}'][:]
            eta_b, phi_b = meta_bins[layer_idx]
            _, calculated_shape = crop_around_truth(img_data, eta_b, phi_b, first_eta, first_phi)
            
            dynamic_shapes[layer_idx] = calculated_shape
            # Save as standard list format [rows, cols] for JSON compatibility
            json_geometry_log[layer_name] = [calculated_shape[0], calculated_shape[1]]
            print(f"  Layer {layer_idx:2d} ({layer_name}): {calculated_shape}")

        # Save the layout configuration JSON file
        with open(config_json, 'w') as j_file:
            json.dump(json_geometry_log, j_file, indent=4)
        print(f"Metadata configuration file successfully saved to: '{config_json}'")

        # Open the output file to populate datasets
        with h5py.File(output_h5, 'w') as f_out:
            # 1. Kinematics/Energy Dataframes
            ds_energy = f_out.create_dataset('energy', (n_events, 1), dtype='f4')
            ds_kinematics = f_out.create_dataset('truth_kinematics', (n_events, 2), dtype='f4')
            
            # 2. Calorimeter Layer Dataframes mapped with custom names
            layer_datasets = {}
            for layer_idx in range(17):
                layer_name = LAYER_MAPPING[layer_idx]
                target_shape = dynamic_shapes[layer_idx]
                layer_datasets[layer_idx] = f_out.create_dataset(
                    layer_name, 
                    (n_events, target_shape[0], target_shape[1]), 
                    dtype='f4'
                )
            
            # Main loop to process each event
            for i, eid in enumerate(event_ids):
                event = events[eid]
                
                # Fetch truth particle data
                truth_eta = event['particles/eta'][0]
                truth_phi = event['particles/phi'][0]
                truth_energy = event['particles/e'][0]
                
                # Save ML target features
                ds_energy[i] = truth_energy
                ds_kinematics[i] = [truth_eta, truth_phi]
                
                # Crop and save all 17 layer matrices
                for layer_idx in range(17):
                    img_data = event[f'layers/{layer_idx}'][:]
                    eta_b, phi_b = meta_bins[layer_idx]
                    
                    cropped_img, _ = crop_around_truth(
                        img_data, eta_b, phi_b, truth_eta, truth_phi
                    )
                    layer_datasets[layer_idx][i] = cropped_img
                
                if i % 1000 == 0:
                    print(f"Progress: {i}/{n_events} showers processed...")

    print(f"Data file '{output_h5}' generated successfully!")

# Execution
if __name__ == "__main__":
    generate_final_h5(
        input_h5='Master_ESD.h5', 
        output_h5='Shower_data_Electron.h5',
        config_json='detector_geometry_config.json'
    )
