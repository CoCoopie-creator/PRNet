"""Supervised PatchTST model adapter.

The architecture mirrors the official PatchTST supervised implementation while
using package-local imports so that baseline code stays isolated from PRNet.
"""

from typing import Optional

import torch
from torch import Tensor, nn

from .backbone import PatchTST_backbone
from .layers import series_decomp


class Model(nn.Module):
    def __init__(
        self,
        configs,
        max_seq_len: Optional[int] = 1024,
        d_k: Optional[int] = None,
        d_v: Optional[int] = None,
        norm: str = "BatchNorm",
        attn_dropout: float = 0.0,
        act: str = "gelu",
        key_padding_mask: bool = "auto",
        padding_var: Optional[int] = None,
        attn_mask: Optional[Tensor] = None,
        res_attention: bool = True,
        pre_norm: bool = False,
        store_attn: bool = False,
        pe: str = "zeros",
        learn_pe: bool = True,
        pretrain_head: bool = False,
        head_type: str = "flatten",
        verbose: bool = False,
        **kwargs,
    ):
        super().__init__()

        c_in = configs.enc_in
        context_window = configs.seq_len
        target_window = configs.pred_len

        backbone_args = dict(
            c_in=c_in,
            context_window=context_window,
            target_window=target_window,
            patch_len=configs.patch_len,
            stride=configs.stride,
            max_seq_len=max_seq_len,
            n_layers=configs.e_layers,
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            d_k=d_k,
            d_v=d_v,
            d_ff=configs.d_ff,
            norm=norm,
            attn_dropout=attn_dropout,
            dropout=configs.dropout,
            act=act,
            key_padding_mask=key_padding_mask,
            padding_var=padding_var,
            attn_mask=attn_mask,
            res_attention=res_attention,
            pre_norm=pre_norm,
            store_attn=store_attn,
            pe=pe,
            learn_pe=learn_pe,
            fc_dropout=configs.fc_dropout,
            head_dropout=configs.head_dropout,
            padding_patch=configs.padding_patch,
            pretrain_head=pretrain_head,
            head_type=head_type,
            individual=configs.individual,
            revin=configs.revin,
            affine=configs.affine,
            subtract_last=configs.subtract_last,
            verbose=verbose,
            **kwargs,
        )

        self.decomposition = configs.decomposition
        if self.decomposition:
            self.decomp_module = series_decomp(configs.kernel_size)
            self.model_trend = PatchTST_backbone(**backbone_args)
            self.model_res = PatchTST_backbone(**backbone_args)
        else:
            self.model = PatchTST_backbone(**backbone_args)

    def forward(self, x):
        if self.decomposition:
            res_init, trend_init = self.decomp_module(x)
            res_init = res_init.permute(0, 2, 1)
            trend_init = trend_init.permute(0, 2, 1)
            x = self.model_res(res_init) + self.model_trend(trend_init)
            return x.permute(0, 2, 1)

        x = self.model(x.permute(0, 2, 1))
        return x.permute(0, 2, 1)
