import torch
from torch.utils.data import Dataset
import numpy as np

class ECGDataset(Dataset):
    def __init__(self, noisy_files, clean_files, transform=None):
        self.noisy_files = noisy_files
        self.clean_files = clean_files
        self.transform = transform
    
    def __len__(self):
        return len(self.noisy_files)
    
    def __getitem__(self, idx):
        noisy = np.load(self.noisy_files[idx])
        clean = np.load(self.clean_files[idx])
        
        if self.transform:
            noisy = self.transform(noisy)
            clean = self.transform(clean)
        else:
            noisy = torch.tensor(noisy, dtype=torch.float32)
            clean = torch.tensor(clean, dtype=torch.float32)
        
        noisy = noisy.unsqueeze(0)
        clean = clean.unsqueeze(0)
        
        return noisy, clean
