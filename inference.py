import torch
import numpy as np
from models.cae_sca import CAE_SCA
from utils.preprocessing import normalize_signal
from utils.visualization import plot_ecg_signals

def inference(sample_noisy_signal):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CAE_SCA().to(device)
    model.load_state_dict(torch.load('checkpoints/cae_sca_epoch30.pth', map_location=device))
    model.eval()

    norm_signal = normalize_signal(sample_noisy_signal)
    input_tensor = torch.tensor(norm_signal, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)  # Shape: (1,1,L)

    with torch.no_grad():
        denoised = model(input_tensor)

    denoised_np = denoised.cpu().numpy().squeeze()  # Shape: (L,)
    noisy_np = norm_signal  # Already normalized 1D numpy array

    plot_ecg_signals(noisy_np, denoised_np)  # Plot noisy vs denoised

    return denoised_np

if __name__ == "__main__":
    # Provide the full correct path, use raw string or forward slashes to avoid escape errors
    noisy_signal_path = r'D:\ECG_SIGNAL_DENOISER\data\processed\noisy\100_segment_5.npy'
    noisy_signal = np.load(noisy_signal_path)

    denoised_signal = inference(noisy_signal)
