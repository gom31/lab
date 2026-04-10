import os
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download, login
import warnings

# Suppress some noisy warnings
warnings.filterwarnings("ignore")

# ✅ 자동 로그인 스크립트 추가
token_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_token.txt")
if os.path.exists(token_path):
    with open(token_path, "r") as f:
        hf_token = f.read().strip()
    login(token=hf_token, add_to_git_credential=False)
    print("✅ Successfully logged in to Hugging Face automatically using token file!")
else:
    print(f"⚠️ Warning: '{token_path}' not found. You might face Meta-Llama access issues.")

class OpenMossSAE(nn.Module):
    """
    Llama Scope (OpenMOSS) 호환 SAE 래퍼입니다.
    기본적으로 4096 -> 131072 (32x) 확장을 가집니다.
    """
    def __init__(self, input_dim=4096, hidden_dim=131072):
        super().__init__()
        self.encoder_linear = nn.Linear(input_dim, hidden_dim, bias=True)
        self.encoder_activation = nn.ReLU()
    
    def forward(self, x):
        return self.encoder_activation(self.encoder_linear(x))

def load_llama_scope_sae(layer=16, expansion="32x", device="cuda"):
    """
    HuggingFace fnlp/Llama-Scope 에서 SAE 가중치를 로드합니다.
    """
    print(f"Loading Llama Scope SAE for Layer {layer} ({expansion})...")
    repo_id = "fnlp/Llama-Scope"
    sae = OpenMossSAE().to(device)
    
    try:
        # 실제 파일 경로는 OpenMOSS 레포지토리 구조를 따릅니다. 
        # (L16R-32x/sae_weights.pt 로 가정. 실패할 경우를 대비하여 빈 SAE로 진행)
        file_path = f"L{layer}R-{expansion}x/sae_weights.pt"
        weight_path = hf_hub_download(repo_id=repo_id, filename=file_path)
        
        state_dict = torch.load(weight_path, map_location=device)
        # 키 맵핑 (OpenMoss 구조 -> Custom SAE 구조)
        mapped_dict = {}
        for k, v in state_dict.items():
            if "W_enc" in k: mapped_dict["encoder_linear.weight"] = v.T
            elif "b_enc" in k: mapped_dict["encoder_linear.bias"] = v
            
        sae.load_state_dict(mapped_dict, strict=False)
        print("✅ Llama Scope weights loaded successfully!")
    except Exception as e:
        print(f"⚠️ Could not load remote weights ({e}). Utilizing fallback uninitialized SAE for demonstration.")
    
    sae.eval()
    for param in sae.parameters():
        param.requires_grad = False
    return sae

def auto_interpret_feature(text, feature_idx, model, tokenizer, device):
    """
    활성화된 텍스트를 기반으로 Llama 3.1 8B에게 해당 텐서 특징의 '키워드'를 묻는 함수
    """
    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are an expert AI interpretability researcher. Your task is to identify the single fundamental keyword, concept, or topic that a specific neural network feature represents, based on the text that activated it.<|eot_id|>
<|start_header_id|>user<|end_header_id|>
Text: "{text}"

Feature #{feature_idx} was highly activated by this text. What is the single most defining keyword or technical concept for this feature? Reply with ONLY the keyword (1-2 words).<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
"""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=5, 
            temperature=0.3,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    return response

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # 1. 모델 로드 (승인받은 메타 라마 3.1 8B 로드)
    llama_id = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    print(f"Loading {llama_id}...")
    tokenizer = AutoTokenizer.from_pretrained(llama_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(
        llama_id,
        output_hidden_states=True,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    model.eval()
    print("✅ Model loaded!")

    # 2. Llama Scope SAE 로드
    sae = load_llama_scope_sae(layer=16, expansion="32x", device=model.device)

    # 3. 테스트할 텍스트 (실제로는 patent_data.csv 에서 배치로 읽어옴)
    test_texts = [
        "A novel method for optimizing semiconductor memory packaging using thermal dissipation structures.",
        "An AI-based computer vision system for autonomous vehicle navigation and object detection."
    ]

    print("\n--- Starting Feature Inference ---")
    for idx, text in enumerate(test_texts):
        print(f"\n[Document {idx+1}]: {text}")
        
        # 3.1 텍스트의 Layer 16 Hidden State 추출
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**inputs)
            # 마지막 토큰(의미를 담고 있는 종단 토큰)의 hidden states 사용
            h_orig = outputs.hidden_states[16][0, -1, :].unsqueeze(0).to(torch.float32)
            
            # 3.2 SAE를 통과시켜 131,072 차원의 활성화 값 도출
            h_expanded = sae(h_orig)
            
            # 3.3 가장 강하게 활성화된 특성 (Top-K) 추출
            top_vals, top_indices = torch.topk(h_expanded, k=3)
            
            active_features = top_indices[0].tolist()
            active_vals = top_vals[0].tolist()
            
            print(f"🔥 Highly Activated Feature Indices: {active_features}")
            print(f"📈 Activation Strengths: {active_vals}")
            
            # 3.4 최고 활성화 뉴런에 대한 오토 인터프리테이션(Auto Interpret) 수행
            primary_feature = active_features[0]
            print(f"🤖 Consulting Llama-3.1 to generate a keyword for Feature #{primary_feature}...")
            keyword = auto_interpret_feature(text, primary_feature, model, tokenizer, model.device)
            print(f"👉 Generated Keyword for Feature #{primary_feature}: **{keyword}**")

if __name__ == "__main__":
    main()
