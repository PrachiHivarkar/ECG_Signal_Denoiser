# utils/visualization.py

import matplotlib.pyplot as plt

def plot_ecg_signals(noisy, denoised, clean=None):
    """
    Plot ECG signals for comparison.

    Parameters:
    - noisy: 1D numpy array, noisy ECG signal
    - denoised: 1D numpy array, denoised ECG signal
    - clean: 1D numpy array, clean ECG signal (optional)
    """
    plt.figure(figsize=(12, 6))
    plt.plot(noisy, label='Noisy ECG', alpha=0.7)
    plt.plot(denoised, label='Denoised ECG', alpha=0.7)
    
    if clean is not None:
        plt.plot(clean, label='Clean ECG', alpha=0.7)
    
    plt.title('ECG Signal Denoising')
    plt.xlabel('Sample Index')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.grid(True)
    print("Plot window opened. Please close the window to continue...")
    plt.show()
