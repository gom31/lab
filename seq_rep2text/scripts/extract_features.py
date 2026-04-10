import os
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target_layer = 16
    output_dir = "data/processed/"
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 원본 데이터 로드
    csv_path = "data/raw/patent_data.csv"
    if os.path.exists(csv_path):
        print(f"Loading data from {csv_path}...")
        df = pd.read_csv(csv_path)
    else:
        print(f"{csv_path} not found! Fallback to dummy data.")
        df = pd.DataFrame({
            "id": ["pat_01", "pat_02"],
            "abstract": [
                "A smart refrigerator system with computer vision...",
                "A method for discovering technical vacancies using AI..."
            ]
        })
    
    # 2. Llama 로드 (추론 모드, FP16)
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3.1-8B")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Meta-Llama-3.1-8B", 
        output_hidden_states=True,
        torch_dtype=torch.float16
    ).to(device)
    model.eval()

    # 3. 특징 추출 및 저장
    print("Extracting Llama Hidden States...")
    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df)):
            inputs = tokenizer(row['abstract'], return_tensors="pt").to(device)
            outputs = model(**inputs)
            
            # shape: [1, Seq_len, 4096] -> [Seq_len, 4096]
            h_orig = outputs.hidden_states[target_layer].squeeze(0).cpu() 
            
            torch.save(h_orig, os.path.join(output_dir, f"{row['id']}.pt"))
            
    print("Extraction Complete!")

if __name__ == "__main__":
    main()
