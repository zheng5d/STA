from typing import List, Optional, Tuple, Union

import torch
from torch import nn
from transformers import BartConfig as STAConfig

from ..decoder import STADecoder
from ..utils import BaseMultimodalModelOutput, Seq2SeqMultimodalModelOutput, shift_tokens_right
from .base import BaseModel
from ..encoder import STAMultimodalEncoder
class STA_model(BaseModel):
    """ 该类实现了一个STA模型，包含 STAMultimodalEncoder 编码器和 STADecoder 解码器 """
    _keys_to_ignore_on_load_missing = ["encoder.embed_tokens.weight", "decoder.embed_tokens.weight"]

    def __init__(self, config: STAConfig):
        super().__init__(config)

        padding_idx, vocab_size = config.pad_token_id, config.vocab_size
        self.shared = nn.Embedding(vocab_size, config.d_model, padding_idx)

        self.encoder = STAMultimodalEncoder(config, self.shared)
        self.decoder = STADecoder(config, self.shared)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.shared

    def set_input_embeddings(self, value):
        self.shared = value
        self.encoder.embed_tokens = self.shared
        self.decoder.embed_tokens = self.shared

    def get_encoder(self):
        return self.encoder

    def get_decoder(self):
        return self.decoder

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        video_input: Optional[torch.FloatTensor] = None,
        video_attention_mask: Optional[torch.LongTensor] = None,
        vit_input: Optional[torch.FloatTensor] = None,
        vit_attention_mask: Optional[torch.LongTensor] = None,
        casual_attention_mask: Optional[torch.LongTensor] = None,
        decoder_input_ids: Optional[torch.LongTensor] = None,
        decoder_attention_mask: Optional[torch.LongTensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        decoder_head_mask: Optional[torch.Tensor] = None,
        cross_attn_head_mask: Optional[torch.Tensor] = None,
        encoder_outputs: Optional[List[torch.FloatTensor]] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        decoder_inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, Seq2SeqMultimodalModelOutput]:
        # different to other models, STA automatically creates decoder_input_ids from
        # input_ids if no decoder_input_ids are provided

        if decoder_input_ids is None and decoder_inputs_embeds is None:
            if input_ids is None:
                raise ValueError(
                    "If no `decoder_input_ids` or `decoder_inputs_embeds` are "
                    "passed, `input_ids` cannot be `None`. Please pass either "
                    "`input_ids` or `decoder_input_ids` or `decoder_inputs_embeds`."
                )

            decoder_input_ids = shift_tokens_right(
                input_ids, self.config.pad_token_id, self.config.decoder_start_token_id
            )

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if encoder_outputs is None:
       
            encoder_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                video_input=video_input,
                video_attention_mask=video_attention_mask,
                vit_input=vit_input,
                vit_attention_mask=vit_attention_mask,
                head_mask=head_mask,
                inputs_embeds=inputs_embeds,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        # If the user passed a tuple for encoder_outputs, we wrap it in a BaseMultimodalModelOutput when return_dict=True
        elif return_dict and not isinstance(encoder_outputs, BaseMultimodalModelOutput):
            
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

        # decoder outputs consists of (dec_features, past_key_value, dec_hidden, dec_attn)

        decoder_outputs = self.decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            encoder_hidden_states=encoder_outputs.last_hidden_state,
            encoder_attention_mask=attention_mask,
            video_hidden_states=encoder_outputs.video_last_hidden_state,
            video_attention_mask=video_attention_mask,
            vit_hidden_states=encoder_outputs.vit_last_hidden_state,
            vit_attention_mask=vit_attention_mask,
            text_hidden_states=encoder_outputs.text_last_hidden_state,
            casual_attention_mask=casual_attention_mask,
            head_mask=decoder_head_mask,
            cross_attn_head_mask=cross_attn_head_mask,
            past_key_values=past_key_values,
            inputs_embeds=decoder_inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        if not return_dict:
            return decoder_outputs + encoder_outputs

        return Seq2SeqMultimodalModelOutput(
            last_hidden_state=decoder_outputs.last_hidden_state,
            past_key_values=decoder_outputs.past_key_values,
            decoder_hidden_states=decoder_outputs.hidden_states,
            decoder_attentions=decoder_outputs.attentions,
            cross_attentions=decoder_outputs.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
            encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
            encoder_video_last_hidden_state=encoder_outputs.video_last_hidden_state,
            encoder_video_hidden_states=encoder_outputs.video_hidden_states,
            encoder_video_attentions=encoder_outputs.video_attentions,
            contrastive_loss=encoder_outputs.contrastive_loss,
        )

