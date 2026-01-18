import torch
from torch.utils.data import DataLoader
import torch.optim as optim
import torch.nn as nn
from models.cae_sca import CAE_SCA
from utils.data_loader import ECGDataset
import glob
import os

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    noisy_files = sorted(glob.glob('data/processed/noisy/*.npy'))
    clean_files = sorted(glob.glob('data/processed/clean/*.npy'))
    
    dataset = ECGDataset(noisy_files, clean_files)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    model = CAE_SCA().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    epochs = 30
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for noisy, clean in dataloader:
            noisy, clean = noisy.to(device), clean.to(device)
            
            optimizer.zero_grad()
            outputs = model(noisy)
            loss = criterion(outputs, clean)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(dataloader):.6f}")
        
        if (epoch + 1) % 5 == 0:
            os.makedirs('checkpoints', exist_ok=True)
            torch.save(model.state_dict(), f'checkpoints/cae_sca_epoch{epoch+1}.pth')
            
if __name__ == "__main__":
    train()
