__author__ = 'yunbo'

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from core.layers.SpatioTemporalLSTMCell_Motion_Highway import SpatioTemporalLSTMCell
from core.layers.MotionGRU import MotionGRU
from core.layers.RealtimePhysicsLayer import RealtimePhysicsLayer

# 定义各通道（Br,Bp,Bt,mask）的取值范围常量
# 顺序必须与数据装载时的通道顺序保持一致：Br, Bp, Bt, mask
# 4_2: Br±3000, Bp±1000, Bt±1000
FITS_MIN_VALUES = torch.tensor([-3000.0, -1000.0, -1000.0,   0.0])
FITS_MAX_VALUES = torch.tensor([ 3000.0,  1000.0,  1000.0, 255.0])
FITS_RANGE_VALUES = FITS_MAX_VALUES - FITS_MIN_VALUES

# 为了兼容旧代码，保留单通道（Br）范围常量
FITS_MIN_VALUE = float(FITS_MIN_VALUES[0])
FITS_MAX_VALUE = float(FITS_MAX_VALUES[0])
FITS_RANGE = FITS_MAX_VALUE - FITS_MIN_VALUE


class RNN(nn.Module):
    def __init__(self, num_layers, num_hidden, configs):
        super(RNN, self).__init__()
        self.configs = configs
        self.patch_height = configs.img_height // configs.patch_size
        self.patch_width = configs.img_width // configs.patch_size
        # original channels remain 4 (Br,Bp,Bt,mask) but we will append 5 physics scalars broadcast to patches internally
        self.phys_dim = 5  # number of scalar physics parameters
        self.base_patch_ch = configs.img_channel * (configs.patch_size ** 2)  # still 4 * patch^2 externally
        # internal effective channel (4+5) * patch^2
        self.patch_ch = (configs.img_channel + self.phys_dim) * (configs.patch_size ** 2)
        self.num_layers = num_layers
        self.num_hidden = num_hidden
        self.neighbour = 3
        self.motion_hidden = 2 * self.neighbour * self.neighbour
        self.MSE_criterion = nn.MSELoss().to(self.configs.device)
        # Weight for temporal gradient regularization (time derivative constraint)
        # Can be overridden via configs.temp_grad_weight; default is 0.1
        self.temp_grad_weight = getattr(self.configs, 'temp_grad_weight', 0.1)
        # ----------------------------------------------------------------------
        # Weight for explicit mask supervision; can be tuned via configs.mask_loss_weight
        self.mask_loss_weight = getattr(self.configs, 'mask_loss_weight', 1.0)
        # ----------------------------------------------------------------------
        # realtime physics layer (produces 5 scalars); they will be broadcast across H,W and concatenated per timestep
        self.physics_layer = RealtimePhysicsLayer().to(self.configs.device)
        
        # 添加数据范围标志，用于区分是否使用FITS数据
        self.is_fits_data = True  # 现在改为FITS数据
        
        # 添加梯度裁剪阈值
        self.grad_clip_norm = 1.0
        
        # 添加内部归一化层，用于处理FITS数据的更大范围
        if self.is_fits_data:
            self.input_norm = nn.InstanceNorm2d(self.patch_ch)
            # 添加每一层的归一化
            self.layer_norms = nn.ModuleList([
                nn.InstanceNorm2d(num_hidden[i] // 4) for i in range(num_layers - 1)
            ])

        cell_list = []
        for i in range(num_layers):
            in_channel = self.patch_ch if i == 0 else num_hidden[i - 1]
            cell_list.append(
                SpatioTemporalLSTMCell(in_channel, num_hidden[i], self.patch_height, self.patch_width,
                                       configs.filter_size, configs.stride, configs.layer_norm),
            )
        enc_list = []
        for i in range(num_layers - 1):
            enc_list.append(
                nn.Conv2d(num_hidden[i], num_hidden[i] // 4, kernel_size=configs.filter_size, stride=2,
                          padding=configs.filter_size // 2),
            )
        motion_list = []
        for i in range(num_layers - 1):
            motion_list.append(
                MotionGRU(num_hidden[i] // 4, self.motion_hidden, self.neighbour)
            )
        dec_list = []
        for i in range(num_layers - 1):
            dec_list.append(
                nn.ConvTranspose2d(num_hidden[i] // 4, num_hidden[i], kernel_size=4, stride=2,
                                   padding=1),
            )
        gate_list = []
        for i in range(num_layers - 1):
            gate_list.append(
                nn.Conv2d(num_hidden[i] * 2, num_hidden[i], kernel_size=configs.filter_size, stride=1,
                          padding=configs.filter_size // 2),
            )
        self.gate_list = nn.ModuleList(gate_list)
        self.cell_list = nn.ModuleList(cell_list)
        self.motion_list = nn.ModuleList(motion_list)
        self.enc_list = nn.ModuleList(enc_list)
        self.dec_list = nn.ModuleList(dec_list)
        # conv_last should output original 4-channel patches (not including physics)
        self.conv_last = nn.Conv2d(num_hidden[num_layers - 1], self.base_patch_ch, 1, stride=1, padding=0, bias=False)
        self.conv_first_v = nn.Conv2d(self.patch_ch, num_hidden[0], 1, stride=1, padding=0, bias=False)

    def forward(self, all_frames, mask_true):
        # Check for NaN or Inf in input
        if torch.isnan(all_frames).any() or torch.isinf(all_frames).any():
            print("WARNING: Input contains NaN or Inf values. Replacing with valid values.")
            all_frames = torch.nan_to_num(all_frames, nan=0.0, posinf=FITS_MAX_VALUE, neginf=FITS_MIN_VALUE)
            
        # [batch, length, height, width, channel] -> [batch, length, channel, height, width]
        frames = all_frames.permute(0, 1, 4, 2, 3).contiguous()
        mask_true = mask_true.permute(0, 1, 4, 2, 3).contiguous()

        # 保存一份物理尺度下的原始输入用于调试
        raw_frames = frames.clone()
        
        # 归一化数据（按通道），并处理 NaN/Inf
        if self.is_fits_data:
            min_vals = FITS_MIN_VALUES.to(frames.device).view(1, 1, -1, 1, 1)  # shape (1,1,C,1,1)
            max_vals = FITS_MAX_VALUES.to(frames.device).view(1, 1, -1, 1, 1)
            range_vals = FITS_RANGE_VALUES.to(frames.device).view(1, 1, -1, 1, 1)

            # NaN/Inf 处理
            frames = torch.nan_to_num(frames, nan=0.0)

            # 通道裁剪
            frames = torch.max(torch.min(frames, max_vals), min_vals)

            # 归一化前三个物理通道，mask 通道单独处理（注意通道位于 dim=2）
            phys_norm = (frames[:, :, :3] - min_vals[:, :, :3]) / range_vals[:, :, :3]
            mask_norm = frames[:, :, 3:4] / 255.0  # mask 范围 [0,255]
            frames = torch.cat([phys_norm, mask_norm], dim=2)

            # 一次性打印输入的数值范围（物理 & 归一化），帮助诊断幅度问题
            if not hasattr(self, "_debug_input_printed"):
                self._debug_input_printed = True
                with torch.no_grad():
                    rf = raw_frames[0]  # [T,C,H,W]
                    nf = frames[0]      # [T,C,H,W]
                    ch_names = ['Br', 'Bp', 'Bt', 'Mask']
                    print("[DEBUG] Raw input stats per channel (min,max):")
                    for c, name in enumerate(ch_names):
                        vmin = float(rf[:, c].min().cpu())
                        vmax = float(rf[:, c].max().cpu())
                        print(f"  {name}: min={vmin:.3f}, max={vmax:.3f}")
                    print("[DEBUG] Normalized input stats per channel (min,max):")
                    for c, name in enumerate(ch_names):
                        vmin = float(nf[:, c].min().cpu())
                        vmax = float(nf[:, c].max().cpu())
                        print(f"  {name}: min={vmin:.5f}, max={vmax:.5f}")
        next_frames = []
        h_t = []
        c_t = []
        h_t_conv = []
        h_t_conv_offset = []
        mean = []

        for i in range(self.num_layers):
            zeros = torch.empty(
                [self.configs.batch_size, self.num_hidden[i], self.patch_height, self.patch_width]).to(
                self.configs.device)
            # 对于FITS数据，修改初始化方式，调整方差以适应更大范围的输入
            if self.is_fits_data:
                # 使用xavier_normal_但调整gain参数以适应更大的数据范围
                nn.init.xavier_normal_(zeros, gain=0.1)  # 减小gain以避免过大的初始值
            else:
                nn.init.xavier_normal_(zeros)
            h_t.append(zeros)
            c_t.append(zeros)

        for i in range(self.num_layers - 1):
            zeros = torch.empty(
                [self.configs.batch_size, self.num_hidden[i] // 4, self.patch_height // 2,
                 self.patch_width // 2]).to(
                self.configs.device)
            if self.is_fits_data:
                nn.init.xavier_normal_(zeros, gain=0.1)
            else:
                nn.init.xavier_normal_(zeros)
            h_t_conv.append(zeros)
            
            zeros = torch.empty(
                [self.configs.batch_size, self.motion_hidden, self.patch_height // 2, self.patch_width // 2]).to(
                self.configs.device)
            if self.is_fits_data:
                nn.init.xavier_normal_(zeros, gain=0.1)
            else:
                nn.init.xavier_normal_(zeros)
            h_t_conv_offset.append(zeros)
            mean.append(zeros)

        mem = torch.empty([self.configs.batch_size, self.num_hidden[0], self.patch_height, self.patch_width]).to(
            self.configs.device)
        motion_highway = torch.empty(
            [self.configs.batch_size, self.num_hidden[0], self.patch_height, self.patch_width]).to(
            self.configs.device)
        if self.is_fits_data:
            nn.init.xavier_normal_(mem, gain=0.1)
            nn.init.xavier_normal_(motion_highway, gain=0.1)
        else:
            nn.init.xavier_normal_(mem)
            nn.init.xavier_normal_(motion_highway)

        # Generate frames for the entire sequence (input + predicted),
        # so loop over total_length rather than total_length-1
        for t in range(self.configs.total_length):
            # compute physics feature maps from normalized physical channels (Br,Bp,Bt)
            group = self.configs.patch_size ** 2
            x_t = frames[:, t]  # (B,4*group,H,W)
            Br_map = x_t[:, 0:group].mean(dim=1, keepdim=True)
            Bp_map = x_t[:, group:2*group].mean(dim=1, keepdim=True)
            Bt_map = x_t[:, 2*group:3*group].mean(dim=1, keepdim=True)
            phys_input = torch.cat([Br_map, Bp_map, Bt_map], dim=1)
            phys_maps = self.physics_layer(phys_input)  # (B,5,H,W)
            # patchify physics maps by repeating along channel dimension
            phys_maps = phys_maps.repeat_interleave(group, dim=1)

            if t < self.configs.input_length:
                net = frames[:, t]
            else:
                # 对于FITS数据，确保生成的数据在有效范围内
                if self.is_fits_data:
                    # 限制x_gen在FITS数据范围内
                    x_gen_constrained = torch.clamp(x_gen, min=FITS_MIN_VALUE, max=FITS_MAX_VALUE)
                    net = mask_true[:, t - self.configs.input_length] * frames[:, t] + \
                          (1 - mask_true[:, t - self.configs.input_length]) * x_gen_constrained
                else:
                    net = mask_true[:, t - self.configs.input_length] * frames[:, t] + \
                          (1 - mask_true[:, t - self.configs.input_length]) * x_gen

            # concatenate physics maps to net (maintains external IO unchanged)
            net = torch.cat([net, phys_maps], dim=1)
            motion_highway = self.conv_first_v(net)
            h_t[0], c_t[0], mem, motion_highway = self.cell_list[0](net, h_t[0], c_t[0], mem, motion_highway)
            net = self.enc_list[0](h_t[0])
            
            # 如果是FITS数据，对net进行数值检查和归一化
            if self.is_fits_data:
                # 确保数值稳定性
                net = torch.clamp(net, -100, 100)
                # 对net应用归一化
                net = self.layer_norms[0](net)
            
            h_t_conv[0], h_t_conv_offset[0], mean[0] = self.motion_list[0](net, h_t_conv_offset[0], mean[0])
            
            # 添加安全检查和归一化
            if self.is_fits_data:
                # 检查并处理可能的NaN或无穷大值
                h_t_conv[0] = torch.nan_to_num(h_t_conv[0], nan=0.0, posinf=100.0, neginf=-100.0)
                # 强制数值范围
                h_t_conv[0] = torch.clamp(h_t_conv[0], -100, 100)
            
            h_t_tmp = self.dec_list[0](h_t_conv[0])
            o_t = torch.sigmoid(self.gate_list[0](torch.cat([h_t_tmp, h_t[0]], dim=1)))
            h_t[0] = o_t * h_t_tmp + (1 - o_t) * h_t[0]

            for i in range(1, self.num_layers - 1):
                h_t[i], c_t[i], mem, motion_highway = self.cell_list[i](h_t[i - 1], h_t[i], c_t[i], mem, motion_highway)
                net = self.enc_list[i](h_t[i])
                
                # 如果是FITS数据，对net进行数值检查和归一化
                if self.is_fits_data:
                    # 确保数值稳定性
                    net = torch.clamp(net, -100, 100)
                    # 对net应用归一化
                    net = self.layer_norms[i](net)
                
                h_t_conv[i], h_t_conv_offset[i], mean[i] = self.motion_list[i](net, h_t_conv_offset[i], mean[i])
                
                # 添加安全检查和归一化
                if self.is_fits_data:
                    # 检查并处理可能的NaN或无穷大值
                    h_t_conv[i] = torch.nan_to_num(h_t_conv[i], nan=0.0, posinf=100.0, neginf=-100.0)
                    # 强制数值范围
                    h_t_conv[i] = torch.clamp(h_t_conv[i], -100, 100)
                
                h_t_tmp = self.dec_list[i](h_t_conv[i])
                o_t = torch.sigmoid(self.gate_list[i](torch.cat([h_t_tmp, h_t[i]], dim=1)))
                h_t[i] = o_t * h_t_tmp + (1 - o_t) * h_t[i]

            h_t[self.num_layers - 1], c_t[self.num_layers - 1], mem, motion_highway = self.cell_list[
                self.num_layers - 1](
                h_t[self.num_layers - 2], h_t[self.num_layers - 1], c_t[self.num_layers - 1], mem, motion_highway)
            x_gen = self.conv_last(h_t[self.num_layers - 1])
            next_frames.append(x_gen)

        # [length, batch, channel, height, width] -> [batch, length, height, width, channel]
        next_frames = torch.stack(next_frames, dim=0).permute(1, 0, 3, 4, 2).contiguous()

        # 一次性打印网络输出（归一化域）的数值范围
        if self.is_fits_data and not hasattr(self, "_debug_output_norm_printed"):
            self._debug_output_norm_printed = True
            with torch.no_grad():
                of = next_frames[0]  # [T,H,W,C]
                ch_names = ['Br', 'Bp', 'Bt', 'Mask']
                print("[DEBUG] Normalized output stats per channel (min,max):")
                for c, name in enumerate(ch_names):
                    vmin = float(of[..., c].min().cpu())
                    vmax = float(of[..., c].max().cpu())
                    print(f"  {name}: min={vmin:.5f}, max={vmax:.5f}")
        
        # 如果是FITS数据，将输出值的范围恢复至各自物理量范围
        if self.is_fits_data:
            min_vals = FITS_MIN_VALUES.to(next_frames.device).view(1, 1, 1, 1, -1)
            range_vals = FITS_RANGE_VALUES.to(next_frames.device).view(1, 1, 1, 1, -1)
            max_vals = FITS_MAX_VALUES.to(next_frames.device).view(1, 1, 1, 1, -1)

            # 反归一化
            next_frames = next_frames * range_vals + min_vals
            # 使用完整序列与 pred_norm 对齐
            all_frames_scaled = all_frames.clone()

            # 裁剪
            next_frames = torch.max(torch.min(next_frames, max_vals), min_vals)
            all_frames_scaled = torch.max(torch.min(all_frames_scaled, max_vals), min_vals)

            # 一次性打印物理尺度输出的数值范围
            if not hasattr(self, "_debug_output_phys_printed"):
                self._debug_output_phys_printed = True
                with torch.no_grad():
                    pf = next_frames[0]  # [T,H,W,C]
                    ch_names = ['Br', 'Bp', 'Bt', 'Mask']
                    print("[DEBUG] Physical output stats per channel (min,max):")
                    for c, name in enumerate(ch_names):
                        vmin = float(pf[..., c].min().cpu())
                        vmax = float(pf[..., c].max().cpu())
                        print(f"  {name}: min={vmin:.3f}, max={vmax:.3f}")

            # 重新归一化用于计算损失
            pred_norm = (next_frames - min_vals) / range_vals
            target_norm = (all_frames_scaled - min_vals) / range_vals

            # 根据 mask 通道生成权重（扩展到物理通道）
            mask_bin = (all_frames_scaled[..., 3] > 0).float().unsqueeze(-1)  # (B,L,H,W,1)
            weight = 1.0 + 4.0 * mask_bin

            diff_sq = (pred_norm[..., :3] - target_norm[..., :3]) ** 2 * weight
            loss = diff_sq.mean()
            # ---------------- Mask supervision -----------------------------
            mask_pred = pred_norm[..., 3]
            mask_gt   = target_norm[..., 3]
            mask_loss = F.mse_loss(mask_pred, mask_gt)
            loss = loss + self.mask_loss_weight * mask_loss
            # ------------------------------------------------------------------
            # Temporal gradient constraint: enforce consistency of dB/dt maps
            # Compute normalized temporal differences for physical channels (Br,Bp,Bt)
            if self.temp_grad_weight > 0:
                dt_pred = pred_norm[:, 1:, ..., :3] - pred_norm[:, :-1, ..., :3]  # (B,L-2,H,W,3)
                dt_gt = target_norm[:, 1:, ..., :3] - target_norm[:, :-1, ..., :3]
                # Align mask weights to temporal slices
                w_dt = weight[:, 1:, ..., :1]  # keep dims for broadcast
                temp_grad_loss = ((dt_pred - dt_gt) ** 2 * w_dt).mean()
                loss = loss + self.temp_grad_weight * temp_grad_loss

            # NaN 保护
            if torch.isnan(loss):
                print("WARNING: NaN loss detected after weighting!")
                loss = torch.tensor(0.1, device=self.configs.device)
        else:
            # 原始图像数据的处理
            loss = self.MSE_criterion(next_frames, all_frames[:, 1:])
        
        # 检查损失是否为NaN
        if torch.isnan(loss):
            print("WARNING: NaN loss detected!")
            # 返回一个小的非零损失，而不是NaN，以便训练继续
            return next_frames, torch.tensor(0.1, device=self.configs.device)
            
        return next_frames, loss
