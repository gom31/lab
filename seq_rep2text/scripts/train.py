import yaml
import torch
from torch.utils.data import DataLoader
from functools import partial
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seq_rep2text.src.models.seq_rep2text import SeqRep2TextModelA, SeqRep2TextModelB
from seq_rep2text.data.dataset import PatentFeatureDataset, collate_fn
from seq_rep2text.src.training.trainer import Trainer
from seq_rep2text.src.training.loss import HybridLoss
import pandas as pd

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def main():
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(ROOT_DIR, "config", "configs", "model_a_config.yaml")
    config = load_config(config_path)
    device = torch.device(config['training'].get('device', "cuda") if torch.cuda.is_available() else "cpu")
    
    # Model configuration (Set 'ModelA' or 'ModelB')
    model_type = config['model'].get('type', 'ModelA')
    
    # 1. 모델 초기화 (Model A vs Model B)
    print(f"Initializing {model_type}...")
    if model_type == 'ModelA':
        model = SeqRep2TextModelA(config).to(device)
        is_encoder_decoder = True
        tokenizer = model.t5_tokenizer
        
        # Train Adapter, T5, and SAE only
        optimizer = torch.optim.AdamW(
            list(model.adapter.parameters()) + list(model.t5.parameters()) + list(model.sae.parameters()),
            lr=float(config['training']['learning_rate']),
            betas=(float(config['training'].get('adam_beta1', 0.9)), float(config['training'].get('adam_beta2', 0.999)))
        )
    else:
        model = SeqRep2TextModelB(config).to(device)
        is_encoder_decoder = False
        tokenizer = model.decoder_tokenizer
        
        # Train LoRA wrapped Decoder and SAE
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=float(config['training']['learning_rate']),
            betas=(float(config['training'].get('adam_beta1', 0.9)), float(config['training'].get('adam_beta2', 0.999)))
        )
        
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model initialized. Trainable parameters: {trainable_params:,}")

    # 2. 데이터셋 세팅 (필요시 더미 CSV 자동 생성)
    csv_path = "data/raw/patent_data.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if not os.path.exists(csv_path):
        pd.DataFrame({
            'id': ['pat_01', 'pat_02'],
            'split': ['train', 'train'],
            'abstract': ['A smart refrigerator system with computer vision...', 'AI vacancy discovery methodology...']
        }).to_csv(csv_path, index=False)
        print(f"Created a sample dataset at {csv_path}")

    train_dataset = PatentFeatureDataset(
        features_dir=config['data'].get('extracted_features_dir', "data/processed/features"),
        csv_path=csv_path,
        split="train",
        llama_id=config['model'].get('llama_id', "meta-llama/Meta-Llama-3.1-8B"),
        target_layer=config['model'].get('target_layer', 16)
    )
    
    custom_collate = partial(collate_fn, tokenizer=tokenizer, is_encoder_decoder=is_encoder_decoder)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['training']['batch_size'], 
        shuffle=True, 
        collate_fn=custom_collate
    )
    
    # 3. 손실 함수 및 트레이너 초기화
    criterion = HybridLoss(alpha=config['training'].get('alpha', 1.0), beta=config['training'].get('beta', 0.1))
    trainer = Trainer(model, optimizer, train_loader, criterion, device)
    
    # 4. 훈련 루프 시작
    print(f"Starting Training on {device}...")
    epochs = config['training'].get('epochs', 10)
    for epoch in range(1, epochs + 1):
        avg_loss = trainer.train_epoch(epoch)
        print(f"Epoch {epoch} Average Loss: {avg_loss:.4f}")
        
        torch.save(model.state_dict(), f"checkpoints/{model_type}_epoch_{epoch}.pt")

if __name__ == "__main__":
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("data/processed/features", exist_ok=True)
    main()
