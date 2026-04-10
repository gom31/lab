import torch
from tqdm import tqdm

class Trainer:
    def __init__(self, model, optimizer, train_loader, criterion, device):
        self.model = model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.criterion = criterion
        self.device = device

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        
        for batch in progress_bar:
            # Llama 추출 텐서 FP16 캐스팅
            h_orig = batch['h_orig'].to(self.device).to(torch.float16)
            target_sem = batch['target_sem'].to(self.device).to(torch.float16)
            labels = batch['labels'].to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass: Recon Loss, Logits, 조작된 텐서
            recon_loss, logits, h_mod = self.model(h_orig=h_orig, labels=labels, target_sem=target_sem)
            
            # Phase 4: Hybrid Loss Calculation
            loss, sem_loss = self.criterion(recon_loss, h_mod, target_sem)
            
            # Backpropagation
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}", 
                'recon': f"{recon_loss.item():.4f}",
                'sem': f"{sem_loss.item():.4f}"
            })
            
        return total_loss / len(self.train_loader)
