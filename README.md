# CAMBER-Inference

PyTorch inference for paired EEG-MEG motor-imagery classification.

`model.py` defines spatial feature extraction, four representation branches, adaptive aggregation, and Anchor prediction mixing. `predict.py` runs classification.

## Usage

Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
python predict.py --checkpoint weights/sub01/fold_0.pt --input epochs.npz --output predictions.npz
```

Input: an NPZ file with paired, preprocessed `eeg` and `meg` arrays of shape `(trials, 64, 1000)` at 250 Hz. Use the corresponding participant/fold model and matching channel order and amplitude units. Required channel names are available through `load_model(...).channel_names`.

Output: `probability` (trials, 3) and `prediction` (trials). Classes: 0 = left hand, 1 = right hand, 2 = both feet.
