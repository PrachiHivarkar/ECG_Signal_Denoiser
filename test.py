import torch
from torch.utils.data import DataLoader
from models.cae_sca import CAE_SCA
from utils.data_loader import ECGDataset
from utils.metrics import snr, prd, rmse
import glob
import numpy as np

def test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load test dataset file paths
    noisy_files = sorted(glob.glob(r'D:\ECG_SIGNAL_DENOISER\data\processed\noisy\*.npy'))
    clean_files = sorted(glob.glob(r'D:\ECG_SIGNAL_DENOISER\data\processed\clean\*.npy'))


    dataset = ECGDataset(noisy_files, clean_files)

    # Check if dataset is empty
    print(f"Number of test samples: {len(dataset)}")
    if len(dataset) == 0:
        print("Dataset is empty! Check your .npy files paths and contents.")
        return

    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    # Load model and weights
    model = CAE_SCA().to(device)
    model.load_state_dict(torch.load('checkpoints/cae_sca_epoch30.pth', map_location=device))
    model.eval()

    snr_list, prd_list, rmse_list = [], [], []

    with torch.no_grad():
        for i, (noisy, clean) in enumerate(dataloader):
            noisy, clean = noisy.to(device), clean.to(device)
            denoised = model(noisy)

            clean_np = clean.cpu().numpy().squeeze()
            denoised_np = denoised.cpu().numpy().squeeze()

            # Debug prints for shapes and NaNs
            print(f"Sample {i}: clean shape {clean_np.shape}, denoised shape {denoised_np.shape}")
            print(f"NaNs in clean? {np.isnan(clean_np).any()}, NaNs in denoised? {np.isnan(denoised_np).any()}")

            # Trim to minimum length if shape mismatch
            if denoised_np.shape != clean_np.shape:
                min_len = min(len(clean_np), len(denoised_np))
                clean_np = clean_np[:min_len]
                denoised_np = denoised_np[:min_len]
                print(f"Shape mismatch corrected by trimming to length {min_len}")

            # Compute metrics
            snr_val = snr(clean_np, denoised_np)
            prd_val = prd(clean_np, denoised_np)
            rmse_val = rmse(clean_np, denoised_np)

            snr_list.append(snr_val)
            prd_list.append(prd_val)
            rmse_list.append(rmse_val)

    print(f"Avg SNR: {np.mean(snr_list):.4f} dB")
    print(f"Avg PRD: {np.mean(prd_list):.4f} %")
    print(f"Avg RMSE: {np.mean(rmse_list):.6f}")

if __name__ == "__main__":
    test()
