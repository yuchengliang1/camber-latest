"""Classify paired preprocessed EEG/MEG epochs from an NPZ file."""
import argparse
from pathlib import Path

import numpy as np
import torch

from model import load_model


def predict(checkpoint, eeg, meg, batch_size=30, device="cpu"):
    """Return class probabilities for paired EEG and MEG epochs."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    eeg, meg = np.asarray(eeg), np.asarray(meg)
    for name, value in (("eeg", eeg), ("meg", meg)):
        if value.ndim != 3 or value.shape[1:] != (64, 1000):
            raise ValueError(f"{name} must have shape (N, 64, 1000).")
        if not np.issubdtype(value.dtype, np.number) or np.iscomplexobj(value):
            raise ValueError(f"{name} must contain real numeric samples.")
    if len(eeg) != len(meg):
        raise ValueError("EEG and MEG trials must be paired in the same order.")
    model = load_model(checkpoint, device)
    outputs = []
    for start in range(0, len(eeg), batch_size):
        inputs = [torch.as_tensor(np.array(x[start:start + batch_size], dtype=np.float32),
                                  device=device) for x in (eeg, meg)]
        outputs.append(model(*inputs).cpu().numpy())
    return np.concatenate(outputs) if outputs else np.empty((0, 3), dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz":
        parser.error("--output must end in .npz")
    if args.output.exists():
        parser.error("Output already exists; choose a new output path.")
    if args.output.resolve() == args.input.resolve() or args.output.resolve() == args.checkpoint.resolve():
        parser.error("Output must not overwrite input or checkpoint.")
    torch.set_num_threads(1)
    with np.load(args.input, allow_pickle=False) as data:
        if not {"eeg", "meg"} <= set(data.files):
            parser.error("Input must contain eeg and meg arrays.")
        if "sampling_frequency_hz" in data and float(data["sampling_frequency_hz"]) != 250.0:
            parser.error("Input sampling frequency must be 250 Hz.")
        model = load_model(args.checkpoint)
        for modality in ("eeg", "meg"):
            name_key = modality + "_channel_names"
            if name_key in data:
                actual = [str(x) for x in data[name_key].tolist()]
                if actual != model.channel_names[modality]:
                    parser.error(f"{modality} channel order does not match checkpoint.")
        probability = predict(args.checkpoint, data["eeg"], data["meg"], args.batch_size, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, probability=probability, prediction=probability.argmax(1))
    print(f"Saved {len(probability)} predictions to {args.output}")


if __name__ == "__main__":
    main()
