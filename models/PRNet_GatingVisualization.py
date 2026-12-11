import torch
import torch.nn as nn
import os


class LatentChannelRecalibration(nn.Module):
    """
    创新点2：基于统计特征的通道重校准模块
    """

    def __init__(self, channel_num, configs):
        super(LatentChannelRecalibration, self).__init__()
        mid_channel = max(1, channel_num // configs.reduction)

        if configs.gate_activation == 'relu':
            activation = nn.ReLU()
        elif configs.gate_activation == 'gelu':
            activation = nn.GELU()
        else:
            activation = nn.ReLU()

        self.gate_mlp = nn.Sequential(
            nn.Linear(channel_num * 2, mid_channel),
            activation,
            nn.Linear(mid_channel, channel_num)
        )
        self.tanh = nn.Tanh()

    def forward(self, x):
        # x: [B, C, D]
        std_pool = torch.std(x, dim=-1)
        energy_pool = torch.mean(torch.abs(x), dim=-1)
        channel_stat = torch.cat([std_pool, energy_pool], dim=-1)
        scores = self.gate_mlp(channel_stat)
        scores = scores.unsqueeze(-1)
        # 双向调制: (1 + tanh) 映射到 (0, 2)
        scale = 1.0 + self.tanh(scores)
        out = x * scale
        return out


class Model(nn.Module):
    """
    PRNet_vis: 专门用于 Neurocomputing 论文行为分析的可视化模型
    功能：自动在测试阶段抓取特定 Batch 的第一个样本并保存到硬盘
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.cycle_len = configs.cycle
        self.d_model = configs.d_model  # 推荐使用 512
        self.dropout_rate = configs.dropout
        self.use_revin = getattr(configs, 'use_revin', True)

        # 1. 投影层
        self.input_proj_x = nn.Linear(self.seq_len, self.d_model)
        self.input_proj_q = nn.Linear(self.seq_len, self.d_model)

        # 2. 创新点1：可学习周期原型
        self.learnable_cycle = nn.Parameter(torch.zeros(self.cycle_len, self.enc_in), requires_grad=True)

        # 3. 创新点2：通道重校准
        self.channel_recalibration = LatentChannelRecalibration(
            channel_num=self.enc_in,
            configs=configs
        )

        # 4. 门控融合
        self.fusion_gating = nn.Linear(2 * self.d_model, self.d_model)
        self.sigmoid = nn.Sigmoid()

        # 5. 输出头
        self.output_proj = nn.Sequential(
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.d_model, self.pred_len)
        )

        # === 【可视化与自动存盘配置】 ===
        self.batch_counter = 0
        self.target_batches = [1, 5, 10, 15, 20]
        self.save_dir = './vis_results_dir'
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
        print(f">>>> [PRNet_vis] 模型已就绪，数据将自动保存至: {self.save_dir} <<<<")

    def forward(self, x, cycle_index):
        # A. 数据标准化
        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
            x_norm = (x - seq_mean) / torch.sqrt(seq_var)
        else:
            x_norm = x

        x_input = x_norm.permute(0, 2, 1)  # [B, C, L]

        # B. 通道重校准：获取 X_recal
        x_emb_raw = self.input_proj_x(x_input)
        x_recal = self.channel_recalibration(x_emb_raw)  # [B, C, D]

        # C. 周期先验提取
        idx_grid = (cycle_index.view(-1, 1) + torch.arange(self.seq_len, device=x.device).view(1, -1)) % self.cycle_len
        q_raw = self.learnable_cycle[idx_grid].permute(0, 2, 1)
        q_emb = self.input_proj_q(q_raw)  # [B, C, D]

        # D. 门控融合：【这里必须改回原始 PRNet.py 的逻辑】
        cat_features = torch.cat([x_recal, q_emb], dim=-1)
        g = self.sigmoid(self.fusion_gating(cat_features))

        # --- 重要修改：回归原始逻辑 ---
        # 原始 PRNet.py 里：g 对应 x_recal，1-g 对应 q_emb
        fused_emb = g * x_recal + (1 - g) * q_emb

        # === 【核心存盘逻辑：只在推理模式下运行】 ===
        if not self.training:
            self.batch_counter += 1

            # 为了让你在论文里好解释：
            # 既然原始模型里 g 作用于 x，那 g 就是“观测权重”
            current_packet = {
                'x_recal': x_recal[0].detach().cpu(),      # 重校准后的特征 [C, D]
                'obs_weight': g[0].detach().cpu(),          # 【注意】这里直接存 g，因为它对应观测数据
                'input_seq': x_norm[0].detach().cpu(),      # 归一化输入波形 [L, C]
                'batch_id': self.batch_counter
            }

            # 保存指定 Batch
            if self.batch_counter in self.target_batches:
                s_path = os.path.join(self.save_dir, f"vis_data_batch_{self.batch_counter}.pth")
                torch.save(current_packet, s_path)

            # 保存最后一个样本
            l_path = os.path.join(self.save_dir, "vis_data_batch_last.pth")
            torch.save(current_packet, l_path)

        # E. 输出头
        output = self.output_proj(fused_emb).permute(0, 2, 1)

        if self.use_revin:
            output = output * torch.sqrt(seq_var) + seq_mean

        return output
