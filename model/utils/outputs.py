from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from transformers.modeling_outputs import BaseModelOutput, Seq2SeqModelOutput


@dataclass
class BaseMultimodalModelOutput(BaseModelOutput):
    last_hidden_state: torch.FloatTensor = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    video_last_hidden_state: torch.FloatTensor = None
    video_hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    video_attentions: Optional[Tuple[torch.FloatTensor]] = None
    vit_last_hidden_state: torch.FloatTensor = None
    vit_hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    text_last_hidden_state: torch.FloatTensor = None
    contrastive_loss: Optional[torch.FloatTensor] = None


@dataclass
class Seq2SeqMultimodalModelOutput(Seq2SeqModelOutput):
    last_hidden_state: torch.FloatTensor = None
    past_key_values: Optional[Tuple[torch.FloatTensor]] = None
    decoder_hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    decoder_attentions: Optional[Tuple[torch.FloatTensor]] = None
    cross_attentions: Optional[Tuple[torch.FloatTensor]] = None
    encoder_last_hidden_state: torch.FloatTensor = None
    encoder_hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    encoder_attentions: Optional[Tuple[torch.FloatTensor]] = None
    encoder_video_last_hidden_state: torch.FloatTensor = None
    encoder_video_hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    encoder_video_attentions: Optional[Tuple[torch.FloatTensor]] = None
    contrastive_loss: Optional[torch.FloatTensor] = None
