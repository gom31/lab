import torch
from torch.utils.data import Dataset
import pandas as pd
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

class PatentFeatureDataset(Dataset):
    def __init__(self, features_dir, csv_path, split="train", llama_id="meta-llama/Meta-Llama-3.1-8B", target_layer=16):
        self.features_dir = features_dir
        self.split = split
        self.llama_id = llama_id
        self.target_layer = target_layer
        os.makedirs(self.features_dir, exist_ok=True)
        
        df = pd.read_csv(csv_path)
        if 'split' in df.columns:
            self.data = df[df['split'] == split].reset_index(drop=True)
        else:
            self.data = df.reset_index(drop=True)
            
        self._ensure_features_extracted()

    def _ensure_features_extracted(self):
        missing_ids = []
        for idx, row in self.data.iterrows():
            patent_id = row.get('id', f"pat_{idx}")
            if not os.path.exists(os.path.join(self.features_dir, f"{patent_id}.pt")):
                text = row.get('abstract') if 'abstract' in row.keys() else row.get('target_text')
                missing_ids.append((idx, patent_id, text))
                
        if missing_ids:
            print(f"[{self.split}] Found {len(missing_ids)} missing feature tensors. Extracting via Llama...")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            tokenizer = AutoTokenizer.from_pretrained(self.llama_id)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                
            model = AutoModelForCausalLM.from_pretrained(
                self.llama_id, output_hidden_states=True, torch_dtype=torch.float16
            ).to(device)
            model.eval()
            
            with torch.no_grad():
                for idx, pid, text in tqdm(missing_ids):
                    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
                    outputs = model(**inputs)
                    h_orig = outputs.hidden_states[self.target_layer].squeeze(0).cpu()
                    torch.save(h_orig, os.path.join(self.features_dir, f"{pid}.pt"))
            
            del model
            torch.cuda.empty_cache()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        patent_id = row.get('id', f"pat_{idx}")
        target_text = row.get('abstract') if 'abstract' in row.keys() else row.get('target_text')
        
        feature_path = os.path.join(self.features_dir, f"{patent_id}.pt")
        h_orig = torch.load(feature_path, map_location="cpu", weights_only=True)
        
        target_sem_features = h_orig.clone() + torch.randn_like(h_orig) * 0.01 

        return {
            "h_orig": h_orig,
            "target_sem": target_sem_features,
            "target_text": target_text
        }

def collate_fn(batch, tokenizer, is_encoder_decoder=True):
    h_orig_list = [item['h_orig'] for item in batch]
    target_sem_list = [item['target_sem'] for item in batch]
    target_texts = [item['target_text'] for item in batch]

    h_orig_padded = torch.nn.utils.rnn.pad_sequence(
        h_orig_list, batch_first=True, padding_value=0.0
    )
    target_sem_padded = torch.nn.utils.rnn.pad_sequence(
        target_sem_list, batch_first=True, padding_value=0.0
    )

    labels = tokenizer(
        target_texts,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )
    
    label_ids = labels.input_ids
    if is_encoder_decoder:
        label_ids[label_ids == tokenizer.pad_token_id] = -100

    return {
        "h_orig": h_orig_padded,
        "target_sem": target_sem_padded,
        "labels": label_ids,
        "attention_mask": labels.attention_mask
    }
