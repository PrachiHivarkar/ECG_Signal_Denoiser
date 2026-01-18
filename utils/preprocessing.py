import wfdb
import numpy as np
import os

def load_mitbih_record(record_name, data_dir="data/raw/mitdb"):
    record_path = os.path.join(data_dir, record_name)
    record = wfdb.rdrecord(record_path)
    ecg_signal = record.p_signal[:, 0]  # First channel
    return ecg_signal

def normalize_signal(signal):
    mean = np.mean(signal)
    std = np.std(signal)
    return (signal - mean) / std

def add_noise(clean_signal, noise_signal, snr_db):
    if len(noise_signal) < len(clean_signal):
        noise_signal = np.tile(noise_signal, int(np.ceil(len(clean_signal) / len(noise_signal))))
    noise_signal = noise_signal[:len(clean_signal)]

    power_signal = np.mean(clean_signal ** 2)
    power_noise = np.mean(noise_signal ** 2)

    snr_linear = 10 ** (snr_db / 10)
    scale_factor = np.sqrt(power_signal / (snr_linear * power_noise))

    noisy_signal = clean_signal + scale_factor * noise_signal
    return noisy_signal

def segment_signal(signal, segment_length=256, overlap=0):
    segments = []
    step = segment_length - overlap
    for start in range(0, len(signal) - segment_length + 1, step):
        seg = signal[start:start + segment_length]
        segments.append(seg)
    return np.array(segments)

def save_segments(segments, folder_path, prefix):
    os.makedirs(folder_path, exist_ok=True)
    for i, seg in enumerate(segments):
        file_path = os.path.join(folder_path, f"{prefix}_segment_{i}.npy")
        np.save(file_path, seg)

if __name__ == "__main__":
    record_list = ["100"]  # Add more record names if needed, e.g., ["100", "101", "102"]
    segment_length = 256
    overlap = 0

    for rec in record_list:
        print(f"Processing record: {rec}")
        clean_signal = load_mitbih_record(rec)
        clean_signal = normalize_signal(clean_signal)

        # Generate dummy noise (replace with real noise if available)
        noise = np.random.normal(0, 1, len(clean_signal))
        snr_db = 10  # Adjust SNR as desired
        noisy_signal = add_noise(clean_signal, noise, snr_db)

        clean_segments = segment_signal(clean_signal, segment_length, overlap)
        noisy_segments = segment_signal(noisy_signal, segment_length, overlap)

        print(f"Saving {len(clean_segments)} segments for clean and noisy signals")

        save_segments(clean_segments, "data/processed/clean", rec)
        save_segments(noisy_segments, "data/processed/noisy", rec)

    print("Preprocessing completed!")
