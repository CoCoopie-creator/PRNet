import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        print(">>>> Using Model: PRNet_no_CA (Ablation: No Channel Attention) <<<<")

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.cycle_len = configs.cycle
        self.d_model = configs.d_model
        self.dropout = configs.dropout
        self.use_revin = configs.use_revin

        # 1. 现状投影层 (X -> d_model)
        self.input_proj_x = nn.Linear(self.seq_len, self.d_model)

        # 2. learnable_cycle 参数：存储全局周期模式 [W, C]
        self.learnable_cycle = torch.nn.Parameter(torch.zeros(self.cycle_len, self.enc_in), requires_grad=True)

        # 3. 周期投影层 (Q -> d_model)
        self.input_proj_q = nn.Linear(self.seq_len, self.d_model)

        # 4. 【核心组件：门控融合层】
        self.gating_layer = nn.Linear(2 * self.d_model, self.d_model)
        self.sigmoid = nn.Sigmoid()

        # 5. 输出投影 (d_model -> pred_len)
        self.output_proj = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model, self.pred_len)
        )

    def forward(self, x, cycle_index):
        # x: [Batch, Seq_Len, Channels]

        # 1. Instance Norm
        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
            x = (x - seq_mean) / torch.sqrt(seq_var)

        # [B, L, C] -> [B, C, L]
        x_input = x.permute(0, 2, 1)

        # 2. 特征提取: X -> X_emb [B, C, D]
        x_emb = self.input_proj_x(x_input)

        # 3. 获取周期先验: Q -> Q_emb [B, C, D]
        gather_index = (cycle_index.view(-1, 1) + torch.arange(self.seq_len, device=cycle_index.device).view(1, -1)) % self.cycle_len
        query_input = self.learnable_cycle[gather_index].permute(0, 2, 1) # [B, C, L]
        q_emb = self.input_proj_q(query_input) # [B, C, D]

        # 4. 门控融合 (Gated Fusion)
        cat_features = torch.cat([x_emb, q_emb], dim=-1)
        gate = self.sigmoid(self.gating_layer(cat_features))
        input_emb = gate * x_emb + (1 - gate) * q_emb

        # 5. 直接进行输出投影
        output = self.output_proj(input_emb).permute(0, 2, 1)

        # 6. Instance Denorm
        if self.use_revin:
            output = output * torch.sqrt(seq_var) + seq_mean

        return output
