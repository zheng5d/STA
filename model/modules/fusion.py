import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel
class VideoQFormer(nn.Module):
    """ Q-Former 模块，用于处理视频特征并生成 Query Tokens """
    def __init__(self, video_feature_dim = 512, hidden_dim = 768, num_queries = 32):
        super().__init__()
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim

        # 可训练的 Query Token（初始化为随机值）
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, hidden_dim))

        # Q-Former 采用 BertModel 作为 Transformer 结构，可通过环境变量覆盖
        qformer_name_or_path = os.environ.get("STA_QFORMER_MODEL", "bert-base-uncased")
        self.qformer = BertModel.from_pretrained(qformer_name_or_path)

        for name, param in self.qformer.named_parameters():
            if "layer.10" in name or "layer.11" in name:
                param.requires_grad = True  # 只更新最后两层
            else:
                param.requires_grad = False


        self.qformer.config.hidden_size = hidden_dim  # 让它匹配 STA Decoder 的 hidden_size
        self.qformer_proj = nn.Linear(768, 512)  # **768 → 512**

        # 线性映射，将 I3D 特征（512 维）映射到 Transformer 需要的 hidden_dim（768 维）
        self.video_proj = nn.Linear(video_feature_dim, hidden_dim)

    def forward(self, video_hidden_states, video_attention_mask):
        """
        Args:
            video_hidden_states: (batch, time_steps=8, feature_dim=512) - I3D 特征
            video_attention_mask: (batch, time_steps=8) - I3D Attention Mask（如果有）

        Returns:
            video_queries: (batch, num_queries=32, hidden_dim=768) - Q-Former 生成的 Query Tokens
        """
        """ 处理视频特征并生成 Query Tokens """
        batch_size = video_hidden_states.shape[0]

        # 线性映射 I3D 特征，使其与 Q-Former 的 Transformer 结构匹配
        video_features = self.video_proj(video_hidden_states)  # (batch, time_steps=8, hidden_dim=768)

        # 复制 Query Tokens（每个 batch 共享相同的 Query Tokens）
        query_tokens = self.query_tokens.expand(batch_size, -1, -1)  # (batch, num_queries=32, hidden_dim=768)
        

        # 计算 Q-Former 的输出
        qformer_output = self.qformer(
            inputs_embeds=query_tokens,  # Query Token 作为输入
            encoder_hidden_states=video_features,  # I3D 处理后的视频特征
            encoder_attention_mask=video_attention_mask,  # I3D Attention Mask（如果需要）
            return_dict=True
        )

        # 提取 Query Token 的表示
        video_queries = qformer_output.last_hidden_state  # (batch, num_queries=32, hidden_dim=768)

        video_queries = self.qformer_proj(video_queries)
        return video_queries  # 作为输入传递给 STA Decoder

class CompactViTAttention(nn.Module):
    """
    在文本特征引导下，从视频帧特征中挑选出队当前文本最相关的信息，并在时间维度上做注意力融合，
    并在时间维度上做注意力融合，最后通过可学习门控完成残差混合
    """
    def __init__(self, d_model=512, num_heads=8):
        super().__init__()
        assert d_model % num_heads == 0, "d_model必须能被num_heads整除"
        
        # 时间维度注意力（8帧）
        self.temporal_attn = nn.MultiheadAttention(d_model, num_heads)
        
        # 文本引导的帧选择
        self.frame_selector = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.ReLU(),
            nn.Linear(d_model//2, 8),
            nn.Sigmoid()
        )
        
        # 残差门控
        self.gate = nn.Sequential(
            nn.Linear(2*d_model, d_model),
            nn.LayerNorm(d_model),
            nn.Sigmoid()
        )

    def forward(self, text_feat, vit_feat):
        """
        text_feat: [B, T, D] 文本特征 (T为文本长度)
        vit_feat: [B, 8, D]  ViT特征 (8个时序帧)
        """
        
        # 步骤1：文本引导的帧选择
        frame_weights = self.frame_selector(text_feat)  # [B, T, 8]
        selected_frames = torch.einsum('btk,bkd->btd', frame_weights, vit_feat)  # [B, T, D]
        
        # 步骤2：时间注意力
        text_as_query = text_feat.permute(1, 0, 2)  # [T, B, D]
        attn_output, _ = self.temporal_attn(
            query=text_as_query,
            key=selected_frames.permute(1,0,2),
            value=selected_frames.permute(1,0,2)
        )
        attn_output = attn_output.permute(1, 0, 2)  # [B, T, D]
        
        # 步骤3：门控残差连接
        gate = self.gate(torch.cat([text_feat, attn_output], dim=-1))
        output = gate * attn_output + (1 - gate) * text_feat
        
        return output


class FineGrainedTextViTAttn(nn.Module):
    """ 
    实现文本引导的多粒度视觉-文本交叉注意力：
    文本引导的视觉区域选择 ->  全局与局部的跨模态注意力 -> 动态融合门控
    """
    def __init__(self, d_model=768, num_heads=8, num_regions=16):
        super().__init__()
        self.d_model = d_model
        self.num_regions = num_regions
        
        # 文本引导的视觉区域选择
        self.region_selector = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.GELU(),
            nn.Linear(d_model//2, num_regions),
            nn.Softmax(dim=-1)
        )
        
        # 多粒度交叉注意力
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads)
        self.local_attn = nn.MultiheadAttention(d_model//2, num_heads)
        
        # 动态融合门控
        self.gate = nn.Sequential(
            nn.Linear(2*d_model, d_model),
            nn.LayerNorm(d_model),
            nn.Sigmoid()
        )

    def forward(self, text_feat, vit_feat):
        """
        text_feat: [B, L, D] 文本特征
        vit_feat: [B, N, D] ViT特征序列 (N=H*W)
        """
        B, L, D = text_feat.shape
        
        # 步骤1：动态区域选择
        region_weights = self.region_selector(text_feat)  # [B, L, R]
        
        # 将ViT特征转换为空间格式
        spatial_feat = vit_feat.view(B, int(vit_feat.size(1)**0.5), 
                                    int(vit_feat.size(1)**0.5), D)
        spatial_feat = spatial_feat.permute(0,3,1,2)  # [B, D, H, W]
        
        # 生成区域特征
        region_feat = F.adaptive_avg_pool2d(spatial_feat, (self.num_regions, self.num_regions))
        region_feat = region_feat.view(B, D, -1).permute(0,2,1)  # [B, R^2, D]
        
        # 步骤2：全局与局部注意力
        global_attn, _ = self.cross_attn(
            text_feat.permute(1,0,2),
            region_feat.permute(1,0,2),
            region_feat.permute(1,0,2)
        )
        global_attn = global_attn.permute(1,0,2)
        
        local_attn, _ = self.local_attn(
            text_feat[:, :, :D//2].permute(1,0,2),
            vit_feat.permute(1,0,2),
            vit_feat.permute(1,0,2)
        )
        local_attn = local_attn.permute(1,0,2)
        
        # 步骤3：动态门控融合
        gate = self.gate(torch.cat([global_attn, local_attn], dim=-1))
        fused_attn = gate * global_attn + (1 - gate) * local_attn
        
        return fused_attn


class DynamicGate(nn.Module):
    """ 
    动态门控网络（基于MOE思想）通过多个专家网络（experts）和一个门控网络（gate）动态选择性地融合输入特征，
    增强模型表达能力
    """
    def __init__(self, d_model, num_experts=4):
        super().__init__()
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2*d_model, d_model),
                nn.GELU(),  # 比 Relu 更平滑
                nn.Linear(d_model, d_model)
            ) for _ in range(num_experts)
        ])
        # 输出每个专家的权重分数
        self.gate = nn.Linear(2*d_model, num_experts)  
        
    def forward(self, residual, new_feat):
        gate_input = torch.cat([residual, new_feat], dim=-1)
        gate_scores = F.softmax(self.gate(gate_input), dim=-1)
        
        expert_outputs = []
        for i, expert in enumerate(self.experts):
            expert_out = expert(gate_input) * gate_scores[..., i:i+1]
            expert_outputs.append(expert_out)
        
        # 将所有加权后的专家输出相加，得到最终结果
        return sum(expert_outputs)

 
# class HierarchicalGate(nn.Module):
#     def __init__(self, d_model):
#         super().__init__()
#         # 第一阶段：粗粒度选择（保留50%）
#         self.coarse_gate = nn.Sequential(
#             nn.Linear(d_model*2, d_model),
#             nn.GELU(),
#             nn.Linear(d_model, 1)
#         )
#         # 第二阶段：多头细粒度选择
#         self.fine_attn = nn.MultiheadAttention(d_model, 4)
        
#     def _gumbel_topk(self, scores, k):
#         """可微分Top-K选择"""
#         gumbel_noise = -torch.log(-torch.log(torch.rand_like(scores)))
#         noisy_scores = (scores + gumbel_noise) / 0.5  # tau=0.5
#         topk_mask = torch.zeros_like(scores).scatter_(
#             -1, 
#             torch.topk(noisy_scores, k, dim=-1).indices,
#             1.0
#         )
#         return torch.sigmoid(scores) * topk_mask  # 保持梯度
    
#     def forward(self, V, T):
#         B, N, d = V.size()
#         T_expanded = T.unsqueeze(1).expand(-1, N, -1)
        
#         # 阶段1：粗筛保留50%
#         coarse_scores = self.coarse_gate(
#             torch.cat([V, T_expanded], dim=-1)
#         ).squeeze(-1)
#         k_coarse = max(1, N//2)
#         coarse_mask = self._gumbel_topk(coarse_scores, k_coarse)
        
#         # 阶段2：细粒度选择至25%
#         refined_V, _ = self.fine_attn(
#             query=T.unsqueeze(0),  # [1, B, d]
#             key=(V * coarse_mask.unsqueeze(-1)).transpose(0,1),
#             value=(V * coarse_mask.unsqueeze(-1)).transpose(0,1)
#         )
#         fine_scores = refined_V.squeeze(0).mean(-1)  # [B]
#         k_fine = max(1, k_coarse//2)
        
#         # 生成最终掩码
#         return coarse_mask * self._gumbel_topk(fine_scores, k_fine).unsqueeze(-1)


class PermuteConvBlock(nn.Module):
    """ 
    处理通道维度的专用模块，在不改变通道数的前提下，用深度可分离卷积给序列维度
    增加一个局部上下文感知，同时通过 LayerNorm 保证数值稳定
    """
    def __init__(self, d_model):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            groups=d_model  # 保持深度可分离卷积
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # 输入x形状: [B, N, d_model]
        x = x.permute(0, 2, 1)  # 转换为 [B, d_model, N]
        x = self.conv(x)         # 卷积处理
        x = x.permute(0, 2, 1)  # 恢复为 [B, N, d_model]
        return self.norm(x)


class HierarchicalGate2(nn.Module):
    """ 
    采用“先粗后细”的两阶段跨模态融合策略
    粗筛：用一个轻量网络给视觉区域打分，筛掉大部分无关区域
    细化：在保留下来的少量区域上精细注意力融合
    """
    def __init__(self, d_model):
        super().__init__()
        self.coarse_gate = nn.Sequential(
            nn.Linear(d_model*2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            PermuteConvBlock(d_model),  # 维度修正模块
            nn.Linear(d_model, 1)
        )
        self.fine_attn = nn.MultiheadAttention(d_model, 1)  # 单头注意力
        
    def _adaptive_topk(self, scores):
        """动态调整的Top-K选择"""
        batch_size, num_regions = scores.shape
        # 根据分数分布动态决定保留比例
        k = torch.clamp(
            (scores.sigmoid().mean(-1) * num_regions).long(), 
            min=max(1, num_regions//4), 
            max=num_regions
        )
        return torch.topk(scores, k.max().item(), dim=-1).indices

    def forward(self, V, T):
        B, N, d = V.size()
        T_expanded = T.unsqueeze(1).expand(-1, N, -1)
        
        # 改进的分数生成（自动处理维度）
        coarse_scores = self.coarse_gate(
            torch.cat([V, T_expanded], -1)  # [B, N, 2d] → [B, N, d] → [B, N, 1]
        ).squeeze(-1)  # [B, N]
        
        # 动态自适应剪枝
        topk_indices = self._adaptive_topk(coarse_scores)
        sparse_mask = torch.zeros_like(coarse_scores).scatter_(
            -1, topk_indices, 1.0
        )
        
        # 带残差的注意力细化
        masked_V = V * sparse_mask.unsqueeze(-1)
        refined_V, _ = self.fine_attn(
            T.unsqueeze(1).transpose(0,1),  # [B,1,d] → [1,B,d]
            masked_V.transpose(0,1),       # [N,B,d]
            masked_V.transpose(0,1)
        )
        return refined_V.squeeze(0), sparse_mask  # [B,d]


class HierarchicalGate(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        # 保留原始结构，仅修改关键路径
        self.coarse_gate = nn.Sequential(
            nn.Linear(d_model*2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1)
        )
        self.fine_attn = nn.MultiheadAttention(d_model, 4)
        
    def _gumbel_topk(self, scores, k):
        """分模式Top-K选择"""
        if self.training:  # 训练模式保留Gumbel
            gumbel_noise = -torch.log(-torch.log(torch.rand_like(scores)))
            scores = (scores + gumbel_noise) / 0.5
        # 推理时直接Top-K
        return torch.zeros_like(scores).scatter_(
            -1, torch.topk(scores, k, dim=-1).indices, 1.0
        )
    
    def forward(self, V, T):
        B, N, d = V.size()
        T_expanded = T.unsqueeze(1).expand(-1, N, -1)
        
        # 阶段1：优化转置操作
        coarse_scores = self.coarse_gate(torch.cat([V, T_expanded], -1)).squeeze(-1)
        k_coarse = max(1, N//2)
        coarse_mask = self._gumbel_topk(coarse_scores, k_coarse)
        
        # 阶段2：合并转置计算
        masked_V = (V * coarse_mask.unsqueeze(-1)).transpose(0,1)
        refined_V, _ = self.fine_attn(
            T.unsqueeze(0), masked_V, masked_V
        )
        # print(_)
        k_fine = max(1, k_coarse//2)
        return coarse_mask * self._gumbel_topk(refined_V.squeeze(0).mean(-1), k_fine).unsqueeze(-1)



class EnhancedChaoticGateV2(nn.Module):
    """ 该类实现了一个 多尺度特征对齐 + 混沌系统融合 + 双路门控 的跨模态融合 """
    def __init__(self, d_model: int, chaos_type: str = 'lorenz', n_heads: int = 4):
        super().__init__()
        # 参数初始化策略改进
        self.chaos_params = nn.ParameterDict({
            'sigma': nn.Parameter(torch.tensor(10.0)),
            'rho': nn.Parameter(torch.tensor(28.0)),
            'beta': nn.Parameter(torch.tensor(8/3)),
            'gamma': nn.Parameter(torch.ones(1)*0.1)
        })
        
        # 多尺度特征对齐模块（维度调整）
        self.proj_v = nn.Linear(d_model, d_model//2)
        self.proj_t = nn.Linear(d_model, d_model//2)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model//2,
            num_heads=n_heads,
            kdim=d_model//2,
            vdim=d_model//2,
            batch_first=True
        )
        self.up_project = nn.Linear(d_model//2, d_model)  # 新增上投影层
        
        # 混合混沌门控系统
        self.chaos_type = chaos_type
        self.chaos_steps = 3
        
        # 双路门控机制
        self.gate_linear = nn.Sequential(
            nn.Linear(2*d_model, d_model),
            nn.Sigmoid()
        )
        self.chaos_gate = nn.Parameter(torch.tensor(0.5))
        
        # 稳定性增强
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def _stabilized_lorenz_step(self, x, h, z):
        """ 带阻尼的稳定Lorenz系统，使用改进的 Lorenz 系统来迭代更新文本和视觉特征 """
        dx = self.chaos_params['sigma']*(h - x) - self.chaos_params['gamma']*x
        dh = x*(self.chaos_params['rho'] - z) - h - self.chaos_params['gamma']*h
        dz = x*h - self.chaos_params['beta']*z - self.chaos_params['gamma']*z
        return dx, dh, dz

    def _chaotic_fusion(self, text_feat, visual_feat):
        """改进的混沌融合核心"""
        z = torch.zeros_like(text_feat)
        
        for _ in range(self.chaos_steps):
            dx, dh, dz = self._stabilized_lorenz_step(
                self.layer_norm(text_feat),
                self.layer_norm(visual_feat),
                z
            )
            text_feat = text_feat + self.chaos_gate*dx
            visual_feat = visual_feat + self.chaos_gate*dh
            z = z + dz
        
        return text_feat, visual_feat

    def forward(self, text_feat, visual_feat):
        # 阶段1：多尺度特征对齐
        proj_text = self.proj_t(text_feat)    # [32, T, 256]
        proj_visual = self.proj_v(visual_feat)  # [32, T, 256]
        
        # 交叉注意力对齐
        aligned_visual, _ = self.cross_attn(
            query=proj_text,
            key=proj_visual,
            value=proj_visual
        )
        aligned_visual = self.up_project(aligned_visual)  # [32, T, 512]
        aligned_visual = self.dropout(F.gelu(aligned_visual))
        
        # 阶段2：混合混沌融合
        chaotic_text, chaotic_visual = self._chaotic_fusion(
            text_feat,  # [32, T, 512]
            aligned_visual  # [32, T, 512]
        )
        
        # 阶段3：双路自适应门控
        gate = self.gate_linear(
            torch.cat([chaotic_text, chaotic_visual], dim=-1)  # [32, T, 1024]
        )  # [32, T, 512]
        fused_feat = gate * chaotic_text + (1 - gate) * chaotic_visual
        
        return self.layer_norm(fused_feat + text_feat)


class EnhancedChaoticGate(nn.Module):
    """ 增强的混沌门控机制，结合了多尺度特征对齐和混沌系统的动态融合 """
    def __init__(self, d_model: int, steps: int = 2, dt: float = 0.1):
        super().__init__()
        # 混沌参数约束初始化 (基于Lorenz系统稳定性要求)
        self.raw_sigma = nn.Parameter(torch.randn(1))  # 初始化为随机值
        self.raw_rho = nn.Parameter(torch.randn(1))
        self.raw_beta = nn.Parameter(torch.randn(1))
        
        # 动态参数 (文献参考：Chaotic Neural Networks with Learnable Parameters)
        self.alpha = nn.Parameter(torch.ones(1))  # 混沌强度系数
        self.steps = steps                        # 迭代步数
        self.dt = nn.Parameter(torch.tensor(dt))  # 可学习时间步长
        
        # 跨模态注意力对齐 (参考：Cross-modal Attention Gates)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, 
            num_heads=4,
            batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        
        # 非线性特征交互 (参考：Nonlinear Interaction Networks)
        self.interaction = nn.Sequential(
            nn.Linear(3*d_model, 2*d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(2*d_model, d_model)
        )
        
        # 稳定性增强模块
        self.register_buffer('eps', torch.tensor(1e-6))  # 数值稳定常数

    def _constrain_parameters(self):
        """约束参数在混沌生成范围内 (文献参考：Controlling Chaos by Feedback)"""
        sigma = 9.9 * torch.sigmoid(self.raw_sigma) + 0.1  # σ ∈ (0.1, 10)
        rho = 25.0 * torch.sigmoid(self.raw_rho) + 3.0     # ρ ∈ (3, 28)
        beta = F.softplus(self.raw_beta) + self.eps        # β ∈ (0, +∞)
        return sigma, rho, beta

    def _lorenz_step(self, x: torch.Tensor, h: torch.Tensor, z: torch.Tensor):
        """四阶龙格-库塔法实现 (文献参考：Numerical Methods for Chaotic Systems)"""
        sigma, rho, beta = self._constrain_parameters()
        
        def deriv(state):
            x, h, z = state
            dx = sigma * (h - x)
            dh = x * (rho - z) - h
            dz = x * h - beta * z
            return torch.stack([dx, dh, dz])
        
        # RK4步骤
        k1 = deriv((x, h, z))
        k2 = deriv((
            x + 0.5*self.dt*k1[0], 
            h + 0.5*self.dt*k1[1], 
            z + 0.5*self.dt*k1[2]
        ))
        k3 = deriv((
            x + 0.5*self.dt*k2[0],
            h + 0.5*self.dt*k2[1],
            z + 0.5*self.dt*k2[2]
        ))
        k4 = deriv((
            x + self.dt*k3[0], 
            h + self.dt*k3[1], 
            z + self.dt*k3[2]
        ))
        
        delta = (k1 + 2*k2 + 2*k3 + k4) / 6
        return (
            x + self.dt*delta[0],
            h + self.dt*delta[1],
            z + self.dt*delta[2]
        )

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """
        改进后的前向传播流程：
        1. 跨模态注意力对齐
        2. 多步混沌动力学演化
        3. 动态门控生成
        """
        # 阶段1：特征对齐 (替代简单插值)
        h_aligned, _ = self.cross_attn(
            query=x,
            key=h,
            value=h,
            need_weights=False
        )
        h = self.norm(x + h_aligned)  # 残差连接
        
        # 阶段2：混沌动力学系统演化
        z = torch.zeros_like(x)  # 初始化隐藏状态
        for _ in range(self.steps):
            x, h, z = self._lorenz_step(
                self.norm(x),
                self.norm(h),
                self.norm(z)
            )
            # 添加层归一化保证数值稳定性
            
        # 阶段3：动态门控生成
        interaction = self.interaction(torch.cat([x, h, x*h], dim=-1))
        gate = torch.sigmoid(self.alpha * interaction)
        
        return gate * x + (1 - gate) * h

    def clip_gradients(self, max_norm: float = 1.0):
        """梯度裁剪方法 (防止混沌系统梯度爆炸)"""
        for param in [self.raw_sigma, self.raw_rho, self.raw_beta]:
            if param.grad is not None:
                param.grad.data.clamp_(-max_norm, max_norm)


class SimplifiedChaoticGate(nn.Module):
    """ 
    该类实现了一个简化版的混沌门控机制，结合了跨模态交互和混沌系统的动态融合，
    利用经典混沌系统引入更丰富的非线性耦合
    保留轻量级、可微分、易训练的扩模态融合和门控结构
    在保证计算效率的前提下，提升模型在多模态场景下的表达能力和稳定性
    """
    def __init__(self, d_model: int, steps: int = 3):
        super().__init__()
        # 固定部分混沌参数 (基于经典Lorenz系统)
        self.sigma = 10.0   # 固定σ参数，保持混沌特性
        self.rho = 28.0     # 固定ρ参数
        self.beta = 8/3     # 固定β参数
        
        # 动态调节参数
        self.alpha = nn.Parameter(torch.tensor(0.5))  # 混沌混合系数
        self.steps = steps  # 演化步数
        
        # 轻量版跨模态交互
        self.cross_proj = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.GELU(),
            nn.Linear(d_model//2, d_model)
        )
        self.norm = nn.LayerNorm(d_model)
        
        # 高效门控生成
        self.gate_net = nn.Linear(d_model, d_model)
        
        # 稳定性优化
        self.dt = 0.04      # 固定时间步长

    def _lorenz_step(self, x, h):
        """简化版欧拉方法代替RK4"""
        dx = self.sigma * (h - x)
        dh = x * (self.rho - 1) - h  # 简化z项计算
        return x + self.dt*dx, h + self.dt*dh

    def forward(self, text, visual):
        # 阶段1：跨模态投影
        visual_proj = self.cross_proj(visual)
        text = self.norm(text + visual_proj)
        
        # 阶段2：简化混沌演化
        chaotic_text, chaotic_visual = text, visual
        for _ in range(self.steps):
            chaotic_text, chaotic_visual = self._lorenz_step(
                self.norm(chaotic_text),
                self.norm(chaotic_visual)
            )
        
        # 阶段3：自适应门控
        gate = torch.sigmoid(self.gate_net(chaotic_text))
        return gate*chaotic_text + (1-gate)*chaotic_visual


class ChaoticGate(nn.Module):
    """ 该类实现了一个基于Lorenz系统的混沌门控机制，结合了跨模态交互和混沌系统的动态融合 """
    def __init__(self, d_model):
        super().__init__()
        # 可学习的Lorenz参数
        self.rho = nn.Parameter(torch.tensor(28.0)) 
        self.sigma = nn.Parameter(torch.tensor(10.0))
        self.beta = nn.Parameter(torch.tensor(8.0/3.0))
        self.alpha = nn.Parameter(torch.ones(1))  # 混沌强度系数
        
        # 非线性映射层
        self.proj = nn.Sequential(
            nn.Linear(3*d_model, d_model),
            nn.Tanh()
        )
        
    def forward(self, x, h):
        """
        x: 文本特征 (B, L, D)
        h: 视觉特征 (B, L', D)
        基于Lorenz系统的混沌动力学演化
        """
        # 特征对齐
        if h.size(1) != x.size(1):
            h = nn.functional.interpolate(h.permute(0,2,1), x.size(1)).permute(0,2,1)
        
        # 构建混沌系统输入
        y = self.proj(torch.cat([x, h, x*h], dim=-1))  # 非线性交互
        
        # 离散化Lorenz方程
        dx = self.sigma * (y - x)  # σ(y-x)
        dy = x * (self.rho - h) - y  # x(ρ-h) - y 
        dz = x * y - self.beta * h  # xy - βh
        
        # 状态融合与归一化
        chaos = torch.stack([dx, dy, dz], dim=-1)  # (B, L, D, 3)
        chaos = chaos.mean(dim=-1)  # 维度压缩
        gate = torch.sigmoid(self.alpha * chaos)
        
        return gate * x + (1 - gate) * h

