import os

import h5py
import numpy as np

# Set your file paths
input_file = '/eos/user/m/msangine/data/lorenzetti/h5/fixed_HitElectron_L3_50to100.h5'
train_file = '/eos/user/m/msangine/data/lorenzetti/h5/train_fixed_HitElectron_L3_50to100.h5'
test_file = '/eos/user/m/msangine/data/lorenzetti/h5/test_fixed_HitElectron_L3_50to100.h5'

# Standard split: 80% train, 20% test
train_ratio = 0.8

def with_event_count(path, n_events):
    """Stamps the actual event count into a filename ('foo.h5' -> 'foo_12345events.h5')."""
    base, ext = os.path.splitext(path)
    return f"{base}_{n_events}events{ext}"


# Write under .tmp names and only rename to the final names on success, so a
# concurrent reader never sees a half-written or truncated file at the real path.
train_tmp = train_file + '.tmp'
test_tmp = test_file + '.tmp'

print(f"Opening {input_file}...")
with h5py.File(input_file, 'r') as f_in:
    # The keys in the Mendeley dataset are typically 'layer_0', 'layer_1', 'layer_2', and 'energy'
    keys = list(f_in.keys())
    num_events = f_in[keys[0]].shape[0]
    train_size = int(num_events * train_ratio)

    print(f"Total events: {num_events}")
    print(f"Training events: {train_size} | Testing events: {num_events - train_size}")

    with h5py.File(train_tmp, 'w') as f_train, h5py.File(test_tmp, 'w') as f_test:
        for key in keys:
            print(f"Processing array: {key}...")
            # Load the data for this key into memory
            data = f_in[key][:]

            # Slice and save to the new files
            f_train.create_dataset(key, data=data[:train_size], compression="gzip")
            f_test.create_dataset(key, data=data[train_size:], compression="gzip")

train_file = with_event_count(train_file, train_size)
test_file = with_event_count(test_file, num_events - train_size)
os.replace(train_tmp, train_file)
os.replace(test_tmp, test_file)

print(f"Splitting complete! You now have {train_file} and {test_file}.")
