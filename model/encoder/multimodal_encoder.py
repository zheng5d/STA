import copy
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from transformers import BartConfig as STAConfig

from ..encoder import STAEncoder
from ..models.base import BaseModel
from ..modules import EnhancedChaoticGateV2
from ..utils import BaseMultimodalModelOutput, Seq2SeqMultimodalModelOutput


class STAMultimodalEncoder(BaseModel):
    _keys_to_ignore_on_load_missing = ["encoder.embed_tokens.weight", "decoder.embed_tokens.weight"]

    def __init__(self, config: STAConfig, embed_tokens: Optional[nn.Embedding] = None):
        super().__init__(config)

        self.encoder = STAEncoder(config, embed_tokens)

        video_config = copy.deepcopy(config)
        overwrite = [prop for prop in dir(video_config) if prop.startswith("video_")]
        for prop in overwrite:
            setattr(video_config, prop[6:], getattr(video_config, prop))
            delattr(video_config, prop)

        vit_config = copy.deepcopy(config)
        overwrite = [prop for prop in dir(vit_config) if prop.startswith("vit_")]
        for prop in overwrite:
            setattr(vit_config, prop[4:], getattr(vit_config, prop))
            delattr(vit_config, prop)

        self.video_encoder = STAEncoder(video_config, embed_tokens)
        self.vit_encoder = STAEncoder(vit_config, embed_tokens)

        self.fusion_strategy = getattr(config, "fusion_strategy", "chaotic")
        self.contrastive_temperature = float(getattr(config, "contrastive_temperature", 0.07))
        if self.fusion_strategy == "chaotic":
            # Keep parameterization aligned with vmt-pretraining for the default main training path.
            self.gate_text_video = EnhancedChaoticGateV2(config.d_model)
            self.gate_text_vit = EnhancedChaoticGateV2(config.d_model)
        else:
            self.gate_text_video = None
            self.gate_text_vit = None

        if self.fusion_strategy in {"gate", "contrastive"}:
            self.traditional_gate_tv = nn.Linear(2 * config.d_model, config.d_model)
            self.traditional_gate_tvit = nn.Linear(2 * config.d_model, config.d_model)
        else:
            self.traditional_gate_tv = None
            self.traditional_gate_tvit = None

        if self.fusion_strategy == "contrastive":
            self.contrastive_text_proj = nn.Linear(config.d_model, config.d_model)
            self.contrastive_video_proj = nn.Linear(config.d_model, config.d_model)
            self.contrastive_vit_proj = nn.Linear(config.d_model, config.d_model)
        else:
            self.contrastive_text_proj = None
            self.contrastive_video_proj = None
            self.contrastive_vit_proj = None

        self.post_init()

    def _interpolate_to_text_len(self, visual_hidden: torch.Tensor, text_len: int) -> torch.Tensor:
        if visual_hidden.size(1) == text_len:
            return visual_hidden
        resized = visual_hidden.permute(0, 2, 1)
        resized = F.interpolate(resized, size=text_len, mode="linear", align_corners=False)
        return resized.permute(0, 2, 1)

    def _traditional_gate_fusion(self, text_feat: torch.Tensor, visual_feat: torch.Tensor, gate: nn.Linear) -> torch.Tensor:
        g = torch.sigmoid(gate(torch.cat([text_feat, visual_feat], dim=-1)))
        return g * text_feat + (1.0 - g) * visual_feat

    def _mean_pool(self, feat: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is None or mask.size(1) != feat.size(1):
            return feat.mean(dim=1)
        m = mask.to(feat.dtype).unsqueeze(-1)
        denom = m.sum(dim=1).clamp_min(1.0)
        return (feat * m).sum(dim=1) / denom

    def _contrastive_loss(
        self,
        text_hidden: torch.Tensor,
        visual_hidden: torch.Tensor,
        text_mask: Optional[torch.Tensor],
        visual_mask: Optional[torch.Tensor],
        visual_proj: nn.Linear,
    ) -> torch.Tensor:
        text_pooled = self._mean_pool(text_hidden, text_mask)
        visual_pooled = self._mean_pool(visual_hidden, visual_mask)

        t = F.normalize(self.contrastive_text_proj(text_pooled), dim=-1)
        v = F.normalize(visual_proj(visual_pooled), dim=-1)
        logits = torch.matmul(t, v.transpose(0, 1)) / max(self.contrastive_temperature, 1e-6)
        targets = torch.arange(logits.size(0), device=logits.device)
        return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.transpose(0, 1), targets))

    def _maybe_fuse(
        self,
        text_hidden: torch.Tensor,
        video_hidden: Optional[torch.Tensor],
        vit_hidden: Optional[torch.Tensor],
        text_mask: Optional[torch.Tensor],
        video_mask: Optional[torch.Tensor],
        vit_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        fused = text_hidden
        contrastive_terms = []

        if video_hidden is not None:
            if self.fusion_strategy == "no_fusion":
                pass
            elif self.fusion_strategy == "gate":
                fused = self._traditional_gate_fusion(fused, video_hidden, self.traditional_gate_tv)
            elif self.fusion_strategy == "contrastive":
                fused = self._traditional_gate_fusion(fused, video_hidden, self.traditional_gate_tv)
                contrastive_terms.append(
                    self._contrastive_loss(fused, video_hidden, text_mask, video_mask, self.contrastive_video_proj)
                )
            else:  # chaotic
                fused = self.gate_text_video(fused, video_hidden)

        if vit_hidden is not None:
            if self.fusion_strategy == "no_fusion":
                pass
            elif self.fusion_strategy == "gate":
                fused = self._traditional_gate_fusion(fused, vit_hidden, self.traditional_gate_tvit)
            elif self.fusion_strategy == "contrastive":
                fused = self._traditional_gate_fusion(fused, vit_hidden, self.traditional_gate_tvit)
                contrastive_terms.append(
                    self._contrastive_loss(fused, vit_hidden, text_mask, vit_mask, self.contrastive_vit_proj)
                )
            else:  # chaotic
                fused = self.gate_text_vit(fused, vit_hidden)

        if not contrastive_terms:
            return fused, None
        return fused, sum(contrastive_terms) / len(contrastive_terms)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        video_input: Optional[torch.FloatTensor] = None,
        video_attention_mask: Optional[torch.LongTensor] = None,
        vit_input: Optional[torch.FloatTensor] = None,
        vit_attention_mask: Optional[torch.LongTensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        encoder_outputs: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, Seq2SeqMultimodalModelOutput]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if encoder_outputs is not None and return_dict and not isinstance(encoder_outputs, BaseMultimodalModelOutput):
            encoder_outputs = BaseMultimodalModelOutput(
                last_hidden_state=encoder_outputs[0],
                hidden_states=encoder_outputs[1] if len(encoder_outputs) > 1 else None,
                attentions=encoder_outputs[2] if len(encoder_outputs) > 2 else None,
                video_last_hidden_state=encoder_outputs[3] if len(encoder_outputs) > 3 else None,
                video_hidden_states=encoder_outputs[4] if len(encoder_outputs) > 4 else None,
                video_attentions=encoder_outputs[5] if len(encoder_outputs) > 5 else None,
                vit_last_hidden_state=encoder_outputs[6] if len(encoder_outputs) > 6 else None,
                vit_hidden_states=encoder_outputs[7] if len(encoder_outputs) > 7 else None,
                text_last_hidden_state=encoder_outputs[8] if len(encoder_outputs) > 8 else None,
            )
            return encoder_outputs

        if encoder_outputs is not None:
            return encoder_outputs

        text_encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        if not return_dict:
            return text_encoder_outputs

        text_hidden = text_encoder_outputs.last_hidden_state
        video_hidden = None
        video_hidden_aligned = None
        video_states = None
        video_attns = None
        vit_hidden = None
        vit_hidden_aligned = None
        vit_states = None

        if video_input is not None:
            video_encoder_outputs = self.video_encoder(
                inputs_embeds=video_input,
                attention_mask=video_attention_mask,
                head_mask=head_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
            video_hidden = video_encoder_outputs.last_hidden_state
            video_hidden_aligned = self._interpolate_to_text_len(video_hidden, text_hidden.size(1))
            video_states = video_encoder_outputs.hidden_states
            video_attns = video_encoder_outputs.attentions

        if vit_input is not None:
            vit_encoder_outputs = self.vit_encoder(
                inputs_embeds=vit_input,
                attention_mask=vit_attention_mask,
                head_mask=head_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
            vit_hidden = vit_encoder_outputs.last_hidden_state
            vit_hidden_aligned = self._interpolate_to_text_len(vit_hidden, text_hidden.size(1))
            vit_states = vit_encoder_outputs.hidden_states

        fused_hidden, contrastive_loss = self._maybe_fuse(
            text_hidden=text_hidden,
            video_hidden=video_hidden_aligned,
            vit_hidden=vit_hidden_aligned,
            text_mask=attention_mask,
            video_mask=video_attention_mask,
            vit_mask=vit_attention_mask,
        )

        return BaseMultimodalModelOutput(
            last_hidden_state=fused_hidden,
            hidden_states=text_encoder_outputs.hidden_states,
            attentions=text_encoder_outputs.attentions,
            video_last_hidden_state=video_hidden,
            video_hidden_states=video_states,
            video_attentions=video_attns,
            vit_last_hidden_state=vit_hidden,
            vit_hidden_states=vit_states,
            text_last_hidden_state=text_hidden,
            contrastive_loss=contrastive_loss,
        )
