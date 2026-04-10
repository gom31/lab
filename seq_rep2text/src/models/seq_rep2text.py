import torch
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    T5ForConditionalGeneration, 
    T5Tokenizer
)
from transformers.modeling_outputs import BaseModelOutput
from peft import get_peft_model, LoraConfig, TaskType

class SparseAutoEncoder(nn.Module):
    """Phase 2: 131k 차원의 희소 오토인코더"""
    def __init__(self, input_dim=4096, hidden_dim=131072):
        super().__init__()
        self.encoder_linear = nn.Linear(input_dim, hidden_dim, bias=True)
        self.encoder_activation = nn.ReLU() # Sparsity 확보
        self.decoder_linear = nn.Linear(hidden_dim, input_dim, bias=True)
        
    def encode(self, x):
        return self.encoder_activation(self.encoder_linear(x))
        
    def decode(self, h):
        return self.decoder_linear(h)


class SeqRep2TextModelBase(nn.Module):
    def __init__(self, llama_model_id="meta-llama/Meta-Llama-3.1-8B", target_layer=16):
        super().__init__()
        self.target_layer = target_layer
        
        # 1. 시퀀스 인코더 로드 (원본 추출용 Llama, 가중치 동결)
        self.llama_tokenizer = AutoTokenizer.from_pretrained(llama_model_id)
        if self.llama_tokenizer.pad_token is None:
            self.llama_tokenizer.pad_token = self.llama_tokenizer.eos_token
            
        self.llama_encoder = AutoModelForCausalLM.from_pretrained(
            llama_model_id, 
            output_hidden_states=True,
            torch_dtype=torch.float16
        )
        for param in self.llama_encoder.parameters():
            param.requires_grad = False 
            
        # 2. SAE 로드 
        self.sae = SparseAutoEncoder(input_dim=4096, hidden_dim=131072)
        
    def phase2_latent_surgery(self, h_orig, target_sem_features=None):
        """
        [Phase 2] Latent Space Surgery via SAE & SEM
        SEM 타겟이 들어오면 가이드에 따라 Sparse 차원에서 변조 시뮬레이션을 진행합니다.
        """
        # (1) 131k 희소 차원으로 분해 확장
        h_expanded = self.sae.encode(h_orig)
        
        # (2) Feature Modulation (여기선 SEM 타겟과 유사해지도록 Dummy 제어 시뮬레이션)
        # 실제 환경에선 target_sem_features가 131k 차원일 수 있으므로 이에 맞춘 변조가 들어갑니다
        # 여기서는 파이프라인 무결성을 위해 구조만 남깁니다.
        h_modulated = h_expanded
        
        # (3) 4096 차원으로 재압축
        h_mod = self.sae.decode(h_modulated)
        return h_mod


class SeqRep2TextModelA(SeqRep2TextModelBase):
    """Phase 3 (Model A): 이기종 어댑터 구조 (Heterogeneous Adapter-based)"""
    def __init__(self, config):
        super().__init__(
            llama_model_id=config['model'].get('llama_id', "meta-llama/Meta-Llama-3.1-8B"),
             target_layer=config['model'].get('target_layer', 16)
        )
        t5_id = config['model'].get('t5_id', "t5-base")
        
        # Llama의 4096 차원을 T5-base의 768 차원으로 축소하는 선형 어댑터
        adapter_in = config['model'].get('adapter_in_dim', 4096)
        adapter_out = config['model'].get('adapter_out_dim', 768)
        self.adapter = nn.Linear(adapter_in, adapter_out)
        
        self.t5_tokenizer = T5Tokenizer.from_pretrained(t5_id)
        self.t5 = T5ForConditionalGeneration.from_pretrained(t5_id)

    def forward(self, h_orig, labels, target_sem=None):
        # 1. Latent Surgery 수행 (4096 -> 131k -> 4096)
        h_mod = self.phase2_latent_surgery(h_orig, target_sem)
        
        # 2. 어댑터를 통한 차원 축소: (Batch, L, 4096) -> (Batch, L, 768)
        h_adapted = self.adapter(h_mod)

        # 3. T5 인코더를 우회하고 디코더 교차어텐션으로 바로 주입하여 능동 생성
        encoder_outputs = BaseModelOutput(last_hidden_state=h_adapted)
        t5_outputs = self.t5(
            encoder_outputs=encoder_outputs,
            labels=labels
        )
        
        # 반환값: Recon Loss (T5 자체 계산), Logits, Surgery 거친 Tensors
        return t5_outputs.loss, t5_outputs.logits, h_mod


class SeqRep2TextModelB(SeqRep2TextModelBase):
    """Phase 3 (Model B): 동기종 직결 구조 (Homogeneous Direct-Injection) + LoRA"""
    def __init__(self, config):
        super().__init__(
            llama_model_id=config['model'].get('llama_id', "meta-llama/Meta-Llama-3.1-8B"),
             target_layer=config['model'].get('target_layer', 16)
        )
        
        # 1. 텍스트 생성을 수행할 Llama 디코더 초기화
        self.decoder_tokenizer = self.llama_tokenizer
        self.llama_decoder = AutoModelForCausalLM.from_pretrained(
            config['model'].get('llama_id', "meta-llama/Meta-Llama-3.1-8B"),
            torch_dtype=torch.float16
        )
        
        # 2. VRAM 절약을 위해 LoRA 적용 (디코더 파라미터 미세조정)
        # q_proj, v_proj 등에 rank 16 크기의 어댑터 적용
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=16,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj"]
        )
        self.llama_decoder = get_peft_model(self.llama_decoder, peft_config)

    def forward(self, h_orig, labels, target_sem=None):
        # 1. Latent Surgery 로직 통과 
        h_mod = self.phase2_latent_surgery(h_orig, target_sem)
        
        # 2. Llama의 inputs_embeds 로 직접 주입(Direct Injection)하여 토큰 바이 토큰 디코딩
        # 이 때 input_ids 대신 inputs_embeds를 사용합니다.
        outputs = self.llama_decoder(
            inputs_embeds=h_mod,
            labels=labels
        )
        
        return outputs.loss, outputs.logits, h_mod
