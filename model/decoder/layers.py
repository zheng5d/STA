from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from transformers import BartConfig as STAConfig
from transformers.activations import ACT2FN

from ..modules import STAAttention, HierarchicalGate
class STADecoderLayer(nn.Module):
    """ 
    该类实现了 Transformer 解码器架构规范并进行多模态动态融合，
    既保留了 STA 的成熟性，也满足了视频 + 视觉区域 + 文本多路信息的搞笑交互
    兼容自回归推理：保留 past_key_value 机制，流畅支持 greedy 和 beam search
    """
    def __init__(self, config: STAConfig):
        super().__init__()
        self.embed_dim = config.d_model
        self.use_qformer = getattr(config, "use_qformer", False)
        self.use_gate = getattr(config, "use_gate", False)
        self.use_latent = getattr(config, "use_latent", False)
        self.use_hss = getattr(config, "use_hss", True)
        self.visual_gate = nn.Sequential(
            nn.Linear(config.d_model * 2, config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, 1)
        )
        # 如果选择使用门控
        if self.use_gate:
            self.gate_cross = nn.Linear(config.d_model, config.d_model)
            self.gate_cross_video = nn.Linear(config.d_model, config.d_model)
            # self.gate_video = nn.Linear(config.d_model, config.d_model)
            self.gate_video = nn.Sequential(
                nn.Linear(config.d_model, config.d_model),
                nn.LayerNorm(config.d_model),  # 🎯 归一化
                nn.Sigmoid()
            )   
            self.gate_video_hidden = nn.Linear(config.d_model, config.d_model)
            # self.gate_video_hidden = nn.Sequential(
            #     nn.Linear(config.d_model, config.d_model),
            #     nn.LayerNorm(config.d_model)  # 🎯 归一化，避免数值不稳定
            # )

            self.gate_vit = nn.Sequential(
                nn.Linear(config.d_model, config.d_model),
                nn.LayerNorm(config.d_model),  # 🎯 归一化
                nn.Sigmoid()
            )
            self.gate_vit_hidden = nn.Linear(config.d_model, config.d_model)


            # self.gate_video = DynamicGate(config.d_model, num_experts=4)  # 4个专家网络
            # self.gate_vit = DynamicGate(config.d_model, num_experts=4)

        self.dropout = config.dropout
        self.activation_fn = ACT2FN[config.activation_function]
        self.activation_dropout = config.activation_dropout
        
        self.self_attn = STAAttention(
            embed_dim=self.embed_dim,
            num_heads=config.decoder_attention_heads,
            dropout=config.attention_dropout,
            is_decoder=True,
            use_latent=self.use_latent,
        )
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)

        self.encoder_attn = STAAttention(
            self.embed_dim,
            config.decoder_attention_heads,
            dropout=config.attention_dropout,
            is_decoder=True,
            use_latent=self.use_latent,
        )
        self.encoder_attn_layer_norm = nn.LayerNorm(self.embed_dim)

        self.video_attn = STAAttention(
            self.embed_dim,
            config.decoder_attention_heads,
            dropout=config.attention_dropout,
            is_decoder=True,
            use_latent=self.use_latent,
        )
        self.video_attn_layer_norm = nn.LayerNorm(self.embed_dim)

        self.vit_attn = STAAttention(
            self.embed_dim,
            config.decoder_attention_heads,
            dropout=config.attention_dropout,
            is_decoder=True,
            use_latent=self.use_latent,
        )

        # self.vit_attn = CompactViTAttention(
        #     d_model=self.embed_dim,
        #     num_heads=config.decoder_attention_heads,
        # )
        self.vit_attn_layer_norm = nn.LayerNorm(self.embed_dim)

        self.text_attn = STAAttention(
            self.embed_dim,
            config.decoder_attention_heads,
            dropout=config.attention_dropout,
            is_decoder=True,
            use_latent=self.use_latent,
        )
        self.text_attn_layer_norm = nn.LayerNorm(self.embed_dim)

        self.fc1 = nn.Linear(self.embed_dim, config.decoder_ffn_dim)
        self.fc2 = nn.Linear(config.decoder_ffn_dim, self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

        self.frame_selector = nn.Sequential(
            nn.Linear(config.d_model, 64),  # 修改为固定维度
            nn.GELU(),
            nn.Linear(64, 8),
        )

        self._gate_cache = None


    def _sparse_visual_selection(self, text_states, vit_states, vit_attention_mask):
        """
        通过文本引导的视觉区域选择，筛选出与文本最相关的视觉区域
        """
        batch_size, num_regions, d_model = vit_states.size()


        if self._gate_cache is None:  # 替换原来的hasattr判断
            self._gate_cache = HierarchicalGate(d_model).to(vit_states.device)
            self.add_module('hierarchical_gate', self._gate_cache)  # 关键注册
            self._gate_cache.eval()
        
        with torch.no_grad():  # 禁用梯度计算
            text_context = text_states.mean(dim=1)
            sparse_mask = self._gate_cache(vit_states, text_context)
        
        # 简化掩码处理
        if vit_attention_mask is not None:
            # 统一处理为2D掩码
            if vit_attention_mask.dim() == 3:
                vit_attention_mask = vit_attention_mask[:, -1, :]  # 取最后时序维度
            elif vit_attention_mask.dim() == 4:
                vit_attention_mask = vit_attention_mask.view(batch_size, -1)
            
            # 动态长度匹配
            mask_len = vit_attention_mask.size(-1)
            if mask_len < num_regions:
                vit_attention_mask = F.pad(vit_attention_mask, 
                    (0, num_regions - mask_len), value=0)
            else:
                vit_attention_mask = vit_attention_mask[..., :num_regions]
            
            sparse_mask = sparse_mask * vit_attention_mask.to(sparse_mask.dtype)
        
        return vit_states * sparse_mask.unsqueeze(-1), sparse_mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        video_hidden_states: Optional[torch.Tensor] = None,
        video_attention_mask: Optional[torch.Tensor] = None,
        vit_hidden_states: Optional[torch.Tensor] = None,
        vit_attention_mask: Optional[torch.Tensor] = None,
        text_hidden_states: Optional[torch.Tensor] = None,
        casual_attention_mask: Optional[torch.LongTensor] = None,
        layer_head_mask: Optional[torch.Tensor] = None,
        cross_attn_layer_head_mask: Optional[torch.Tensor] = None,
        video_attn_layer_head_mask: Optional[torch.Tensor] = None, # TODO: add support for this later
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = True,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`): attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
            encoder_hidden_states (`torch.FloatTensor`):
                cross attention input to the layer of shape `(batch, seq_len, embed_dim)`
            encoder_attention_mask (`torch.FloatTensor`): encoder attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
            layer_head_mask (`torch.FloatTensor`): mask for attention heads in a given layer of size
                `(encoder_attention_heads,)`.
            cross_attn_layer_head_mask (`torch.FloatTensor`): mask for cross-attention heads in a given layer of
                size `(decoder_attention_heads,)`.
            past_key_value (`Tuple(torch.FloatTensor)`): cached past key and value projection states
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
        """
        residual = hidden_states

        # Self Attention
        # decoder uni-directional self-attention cached key/values tuple is at positions 1,2
        self_attn_past_key_value = past_key_value[:2] if past_key_value is not None else None
        # add present self-attn cache to positions 1,2 of present_key_value tuple
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            past_key_value=self_attn_past_key_value,
            attention_mask=attention_mask,
            layer_head_mask=layer_head_mask,
            output_attentions=output_attentions,
        )
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)


        # Cross-Attention Block
        cross_attn_present_key_value = None
        cross_attn_weights = None
        if encoder_hidden_states is not None:
            residual = hidden_states

            # cross_attn cached key/values tuple is at indices 2,3 of present_key_value tuple
            cross_attn_past_key_value = past_key_value[2:4] if past_key_value is not None else None
            hidden_states, cross_attn_weights, cross_attn_present_key_value = self.encoder_attn(
                hidden_states=hidden_states,
                key_value_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
                layer_head_mask=cross_attn_layer_head_mask,
                past_key_value=cross_attn_past_key_value,
                output_attentions=output_attentions,
            )
            hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)


            if self.use_gate:
                # ✅ 使用门控融合
                G_cross = torch.sigmoid(self.gate_cross(residual) + self.gate_cross_video(hidden_states))
                hidden_states = G_cross * hidden_states + (1 - G_cross) * residual
            else:
                # ✅ 原始 Transformer 计算
                hidden_states = residual + hidden_states

            # hidden_states = residual + hidden_states

            hidden_states = self.encoder_attn_layer_norm(hidden_states)

            # add cross-attn to indices 2,3 of present_key_value tuple
            present_key_value += cross_attn_present_key_value
        else:
            present_key_value += (None, None) # TODO: consider nesting tuples instead of concatenating them

        # Video-Attention Block
        video_attn_present_key_value = None
        video_attn_weights = None
        if video_hidden_states is not None:
            residual = hidden_states

            # cross_attn cached key/values tuple is at indices 4,5 of present_key_value tuple
            video_attn_past_key_value = past_key_value[4:6] if past_key_value is not None else None

            
            hidden_states, video_attn_weights, video_attn_present_key_value = self.video_attn(
                hidden_states=hidden_states,
                key_value_states=video_hidden_states,
                attention_mask=casual_attention_mask,
                layer_head_mask=video_attn_layer_head_mask,
                past_key_value=video_attn_past_key_value,
            )


            hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)

            if self.use_gate:
                # ✅ 使用门控融合
                G_video = torch.sigmoid(self.gate_video(residual) + self.gate_video_hidden(hidden_states))
                # print(f"G_video (batch mean): {G_video.mean().item():.4f}, min: {G_video.min().item():.4f}, max: {G_video.max().item():.4f}")
                hidden_states = G_video * hidden_states + (1 - G_video) * residual
            else:
                # ✅ 原始 Transformer 计算
                hidden_states = residual + hidden_states

            # hidden_states = residual + hidden_states
            hidden_states = self.video_attn_layer_norm(hidden_states)

            # add cross-attn to indices 4,5 of present_key_value tuple
            present_key_value += video_attn_present_key_value
        else:
            present_key_value += (None, None) # TODO: consider nesting tuples instead of concatenating them

        # Vit-Attention Block改进部分
        vit_attn_present_key_value = None
        vit_attn_weights = None
        if vit_hidden_states is not None:
            # 阶段1：动态视觉特征选择（可通过 use_hss 关闭）
            gate_scores = None
            if self.use_hss:
                selected_vit, gate_scores = self._sparse_visual_selection(
                    hidden_states,
                    vit_hidden_states,
                    vit_attention_mask
                )
            else:
                selected_vit = vit_hidden_states


            residual = hidden_states
            vit_attn_past_key_value = past_key_value[6:8] if past_key_value else None

            # 使用筛选后的视觉特征
            hidden_states, vit_attn_weights, vit_attn_present_key_value = self.vit_attn(
                hidden_states=hidden_states,
                key_value_states=selected_vit,  # 使用筛选后的特征
                attention_mask=vit_attention_mask,
                layer_head_mask=cross_attn_layer_head_mask,
                past_key_value=vit_attn_past_key_value,
            )

            hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)

            # 改进的门控融合（结合稀疏选择信息）
            if self.use_gate:
                gate_scores_term = gate_scores.unsqueeze(-1) if gate_scores is not None else 0.0
                G_vit = torch.sigmoid(
                    self.gate_vit(residual) +
                    self.gate_vit_hidden(hidden_states) +
                    gate_scores_term  # 融入区域重要性（w/o HSS 时该项为 0）
                )
                hidden_states = G_vit * hidden_states + (1 - G_vit) * residual
            else:
                hidden_states = residual + hidden_states

            hidden_states = self.vit_attn_layer_norm(hidden_states)
            present_key_value += vit_attn_present_key_value
        else:
            present_key_value += (None, None)

        # Fully Connected
        residual = hidden_states
        hidden_states = self.activation_fn(self.fc1(hidden_states))
        hidden_states = nn.functional.dropout(hidden_states, p=self.activation_dropout, training=self.training)
        hidden_states = self.fc2(hidden_states)
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states
        hidden_states = self.final_layer_norm(hidden_states)

        # if torch.mean(hidden_states).item() < 1e-6:
        #     print("⚠️ WARNING: hidden_states 数值过小，可能导致生成空文本!")
        #     print(torch.mean(hidden_states).item())
        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights, cross_attn_weights) # TODO: add video attention weights

        if use_cache:
            outputs += (present_key_value,)

        return outputs
