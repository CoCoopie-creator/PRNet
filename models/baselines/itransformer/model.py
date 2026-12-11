import torch
import torch.nn as nn

from .attention import AttentionLayer, FullAttention
from .embedding import DataEmbeddingInverted
from .layers import Encoder, EncoderLayer


class Model(nn.Module):
    """iTransformer for multivariate long-term forecasting."""

    def __init__(self, configs):
        super().__init__()
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.use_norm = bool(configs.use_norm)
        self.class_strategy = configs.class_strategy

        self.enc_embedding = DataEmbeddingInverted(
            configs.seq_len, configs.d_model, configs.dropout
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            attention_dropout=configs.dropout,
                            output_attention=configs.output_attention,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model),
        )
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_enc, x_mark_enc):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(
                torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
            )
            x_enc = x_enc / stdev

        variate_count = x_enc.shape[2]
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attentions = self.encoder(enc_out)
        dec_out = self.projector(enc_out).permute(0, 2, 1)[:, :, :variate_count]

        if self.use_norm:
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1)
        return dec_out, attentions

    def forward(self, x_enc, x_mark_enc, x_dec=None, x_mark_dec=None, mask=None):
        dec_out, attentions = self.forecast(x_enc, x_mark_enc)
        if self.output_attention:
            return dec_out[:, -self.pred_len :, :], attentions
        return dec_out[:, -self.pred_len :, :]
