import numpy as np

def snr(clean, denoised):
    if clean.size == 0 or denoised.size == 0:
        print("Warning: Empty signal passed to SNR")
        return float('nan')
    noise = clean - denoised
    power_signal = np.sum(clean ** 2)
    power_noise = np.sum(noise ** 2)
    if power_noise == 0:
        return float('inf')
    return 10 * np.log10(power_signal / power_noise)

def prd(clean, denoised):
    if clean.size == 0 or denoised.size == 0:
        print("Warning: Empty signal passed to PRD")
        return float('nan')
    numerator = np.sqrt(np.sum((clean - denoised) ** 2))
    denominator = np.sqrt(np.sum(clean ** 2))
    if denominator == 0:
        return float('nan')
    return (numerator / denominator) * 100

def rmse(clean, denoised):
    if clean.size == 0 or denoised.size == 0:
        print("Warning: Empty signal passed to RMSE")
        return float('nan')
    return np.sqrt(np.mean((clean - denoised) ** 2))
