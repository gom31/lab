import torch
import torch.nn as nn

class HybridLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=0.1):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        # MSE 손실을 사용해 SEM 특징 일관성을 측정 (목적 함수에 맞춰 Cosine Embedding 등으로 변경 가능)
        self.sem_criterion = nn.MSELoss()

    def forward(self, recon_loss, h_mod, target_sem):
        """
        Phase 4: Hybrid Loss Training
        recon_loss: 모델에서 자체 계산된 CrossEntropy Loss (L_Recon)
        h_mod: SAE 변조 및 디코딩을 거친 텐서
        target_sem: 구조방정식 기반으로 도출된 이상적인 타겟 텐서
        """
        # (1) L_SEM_Consistency
        loss_sem_consistency = self.sem_criterion(h_mod, target_sem)
        
        # (2) L_total 계산
        loss_total = (self.alpha * recon_loss) + (self.beta * loss_sem_consistency)
        return loss_total, loss_sem_consistency