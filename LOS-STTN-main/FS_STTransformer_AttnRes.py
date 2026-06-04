# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
import numpy as np
from GCN_models import GCN


def get_sinusoid_encoding_table(n_position, d_model):
    def cal_angle(position, hid_idx):
        return position / np.power(10000, 2 * (hid_idx // 2) / d_model)

    def get_posi_angle_vec(position):
        return [cal_angle(position, hid_j) for hid_j in range(d_model)]

    sinusoid_table = np.array(
        [get_posi_angle_vec(pos_i) for pos_i in range(n_position)],
        dtype=np.float32
    )
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])
    return torch.from_numpy(sinusoid_table)


class FlowSpeed(nn.Module):
    def __init__(self, num_of_nodes):
        super(FlowSpeed, self).__init__()
        self.Kj = nn.Parameter(torch.ones(size=(num_of_nodes, 1)))
        self.Vf = nn.Parameter(torch.ones(size=(num_of_nodes, 1)))
        nn.init.xavier_normal_(self.Kj.data)
        nn.init.xavier_normal_(self.Vf.data)

    def forward(self, speed):
        flow = self.Kj * (speed - torch.pow(speed, 2) / (self.Vf + 1e-5))
        return flow


class GateFusion(nn.Module):
    """
    门控融合:
        g = sigmoid(W_self(self_feat) + W_cross(cross_feat))
        out = g * self_feat + (1 - g) * cross_feat
    """
    def __init__(self, embed_size):
        super(GateFusion, self).__init__()
        self.self_linear = nn.Linear(embed_size, embed_size)
        self.cross_linear = nn.Linear(embed_size, embed_size)

    def forward(self, self_feat, cross_feat):
        gate = torch.sigmoid(self.self_linear(self_feat) + self.cross_linear(cross_feat))
        return gate * self_feat + (1.0 - gate) * cross_feat


class DepthAttentionResidual(nn.Module):
    """
    Attention Residual over Depth
    当前层输出对前面所有层输出做深度维注意力聚合。
    history: list of tensors, each tensor shape [B, N, T, C]
    current: shape [B, N, T, C]
    """
    def __init__(self, embed_size):
        super(DepthAttentionResidual, self).__init__()
        self.q_proj = nn.Linear(embed_size, embed_size)
        self.k_proj = nn.Linear(embed_size, embed_size)
        self.v_proj = nn.Linear(embed_size, embed_size)

        self.curr_gate = nn.Linear(embed_size, embed_size)
        self.hist_gate = nn.Linear(embed_size, embed_size)
        self.norm = nn.LayerNorm(embed_size)

    def forward(self, current, history):
        if history is None or len(history) == 0:
            return current

        # [B, N, T, L, C]
        hist = torch.stack(history, dim=3)

        q = self.q_proj(current).unsqueeze(3)      # [B, N, T, 1, C]
        k = self.k_proj(hist)                      # [B, N, T, L, C]
        v = self.v_proj(hist)                      # [B, N, T, L, C]

        scores = (q * k).sum(dim=-1) / math.sqrt(current.size(-1))  # [B, N, T, L]
        alpha = torch.softmax(scores, dim=3).unsqueeze(-1)          # [B, N, T, L, 1]

        residual = (alpha * v).sum(dim=3)                           # [B, N, T, C]

        beta = torch.sigmoid(self.curr_gate(current) + self.hist_gate(residual))
        out = beta * current + (1.0 - beta) * residual
        out = self.norm(out)
        return out


class SpatialScaledDotProductforCrossAttention(nn.Module):
    """
    空间维 cross-attention
    输入:
        Qf, Kf, Vf, Qs, Ks, Vs : [B, H, T, N, D]
    输出:
        flow-flow, flow-speed, speed-flow, speed-speed
        均为 [B, H, T, N, D]
    """
    def __init__(self):
        super(SpatialScaledDotProductforCrossAttention, self).__init__()

    def forward(self, Qf, Kf, Vf, Qs, Ks, Vs):
        d_k = Qf.size(-1)

        scores_ff = torch.matmul(Qf, Kf.transpose(-1, -2)) / math.sqrt(d_k)
        scores_fs = torch.matmul(Qf, Ks.transpose(-1, -2)) / math.sqrt(d_k)
        scores_sf = torch.matmul(Qs, Kf.transpose(-1, -2)) / math.sqrt(d_k)
        scores_ss = torch.matmul(Qs, Ks.transpose(-1, -2)) / math.sqrt(d_k)

        attn_ff = torch.softmax(scores_ff, dim=-1)
        attn_fs = torch.softmax(scores_fs, dim=-1)
        attn_sf = torch.softmax(scores_sf, dim=-1)
        attn_ss = torch.softmax(scores_ss, dim=-1)

        context_ff = torch.matmul(attn_ff, Vf)
        context_fs = torch.matmul(attn_fs, Vs)
        context_sf = torch.matmul(attn_sf, Vf)
        context_ss = torch.matmul(attn_ss, Vs)

        return context_ff, context_fs, context_sf, context_ss


class TemporalScaledDotProductforCrossAttention(nn.Module):
    """
    时间维 cross-attention
    输入:
        Qf, Kf, Vf, Qs, Ks, Vs : [B, H, N, T, D]
    输出:
        flow-flow, flow-speed, speed-flow, speed-speed
        均为 [B, H, N, T, D]
    """
    def __init__(self):
        super(TemporalScaledDotProductforCrossAttention, self).__init__()

    def forward(self, Qf, Kf, Vf, Qs, Ks, Vs):
        d_k = Qf.size(-1)

        scores_ff = torch.matmul(Qf, Kf.transpose(-1, -2)) / math.sqrt(d_k)
        scores_fs = torch.matmul(Qf, Ks.transpose(-1, -2)) / math.sqrt(d_k)
        scores_sf = torch.matmul(Qs, Kf.transpose(-1, -2)) / math.sqrt(d_k)
        scores_ss = torch.matmul(Qs, Ks.transpose(-1, -2)) / math.sqrt(d_k)

        attn_ff = torch.softmax(scores_ff, dim=-1)
        attn_fs = torch.softmax(scores_fs, dim=-1)
        attn_sf = torch.softmax(scores_sf, dim=-1)
        attn_ss = torch.softmax(scores_ss, dim=-1)

        context_ff = torch.matmul(attn_ff, Vf)
        context_fs = torch.matmul(attn_fs, Vs)
        context_sf = torch.matmul(attn_sf, Vf)
        context_ss = torch.matmul(attn_ss, Vs)

        return context_ff, context_fs, context_sf, context_ss


class SpatialMultiHeadCrossAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super(SpatialMultiHeadCrossAttention, self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads

        assert self.head_dim * heads == embed_size, \
            "Embedding size needs to be divisible by heads"

        self.W_fQ = nn.Linear(embed_size, embed_size, bias=False)
        self.W_fK = nn.Linear(embed_size, embed_size, bias=False)
        self.W_fV = nn.Linear(embed_size, embed_size, bias=False)

        self.W_sQ = nn.Linear(embed_size, embed_size, bias=False)
        self.W_sK = nn.Linear(embed_size, embed_size, bias=False)
        self.W_sV = nn.Linear(embed_size, embed_size, bias=False)

        self.attn = SpatialScaledDotProductforCrossAttention()

        self.fc_ff = nn.Linear(embed_size, embed_size)
        self.fc_fs = nn.Linear(embed_size, embed_size)
        self.fc_sf = nn.Linear(embed_size, embed_size)
        self.fc_ss = nn.Linear(embed_size, embed_size)

    def forward(self, flow_x, speed_x):
        # flow_x, speed_x: [B, N, T, C]
        B, N, T, C = flow_x.shape

        Qf = self.W_fQ(flow_x).view(B, N, T, self.heads, self.head_dim).permute(0, 3, 2, 1, 4)  # [B,H,T,N,D]
        Kf = self.W_fK(flow_x).view(B, N, T, self.heads, self.head_dim).permute(0, 3, 2, 1, 4)
        Vf = self.W_fV(flow_x).view(B, N, T, self.heads, self.head_dim).permute(0, 3, 2, 1, 4)

        Qs = self.W_sQ(speed_x).view(B, N, T, self.heads, self.head_dim).permute(0, 3, 2, 1, 4)
        Ks = self.W_sK(speed_x).view(B, N, T, self.heads, self.head_dim).permute(0, 3, 2, 1, 4)
        Vs = self.W_sV(speed_x).view(B, N, T, self.heads, self.head_dim).permute(0, 3, 2, 1, 4)

        context_ff, context_fs, context_sf, context_ss = self.attn(Qf, Kf, Vf, Qs, Ks, Vs)

        def merge_heads(x):
            # [B,H,T,N,D] -> [B,N,T,C]
            x = x.permute(0, 3, 2, 1, 4).contiguous()
            return x.view(B, N, T, C)

        out_ff = self.fc_ff(merge_heads(context_ff))
        out_fs = self.fc_fs(merge_heads(context_fs))
        out_sf = self.fc_sf(merge_heads(context_sf))
        out_ss = self.fc_ss(merge_heads(context_ss))

        return out_ff, out_fs, out_sf, out_ss


class TemporalMultiHeadCrossAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super(TemporalMultiHeadCrossAttention, self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads

        assert self.head_dim * heads == embed_size, \
            "Embedding size needs to be divisible by heads"

        self.W_fQ = nn.Linear(embed_size, embed_size, bias=False)
        self.W_fK = nn.Linear(embed_size, embed_size, bias=False)
        self.W_fV = nn.Linear(embed_size, embed_size, bias=False)

        self.W_sQ = nn.Linear(embed_size, embed_size, bias=False)
        self.W_sK = nn.Linear(embed_size, embed_size, bias=False)
        self.W_sV = nn.Linear(embed_size, embed_size, bias=False)

        self.attn = TemporalScaledDotProductforCrossAttention()

        self.fc_ff = nn.Linear(embed_size, embed_size)
        self.fc_fs = nn.Linear(embed_size, embed_size)
        self.fc_sf = nn.Linear(embed_size, embed_size)
        self.fc_ss = nn.Linear(embed_size, embed_size)

    def forward(self, flow_x, speed_x):
        # flow_x, speed_x: [B, N, T, C]
        B, N, T, C = flow_x.shape

        Qf = self.W_fQ(flow_x).view(B, N, T, self.heads, self.head_dim).permute(0, 3, 1, 2, 4)  # [B,H,N,T,D]
        Kf = self.W_fK(flow_x).view(B, N, T, self.heads, self.head_dim).permute(0, 3, 1, 2, 4)
        Vf = self.W_fV(flow_x).view(B, N, T, self.heads, self.head_dim).permute(0, 3, 1, 2, 4)

        Qs = self.W_sQ(speed_x).view(B, N, T, self.heads, self.head_dim).permute(0, 3, 1, 2, 4)
        Ks = self.W_sK(speed_x).view(B, N, T, self.heads, self.head_dim).permute(0, 3, 1, 2, 4)
        Vs = self.W_sV(speed_x).view(B, N, T, self.heads, self.head_dim).permute(0, 3, 1, 2, 4)

        context_ff, context_fs, context_sf, context_ss = self.attn(Qf, Kf, Vf, Qs, Ks, Vs)

        def merge_heads(x):
            # [B,H,N,T,D] -> [B,N,T,C]
            x = x.permute(0, 2, 3, 1, 4).contiguous()
            return x.view(B, N, T, C)

        out_ff = self.fc_ff(merge_heads(context_ff))
        out_fs = self.fc_fs(merge_heads(context_fs))
        out_sf = self.fc_sf(merge_heads(context_sf))
        out_ss = self.fc_ss(merge_heads(context_ss))

        return out_ff, out_fs, out_sf, out_ss


class STransformer(nn.Module):
    def __init__(self, embed_size, heads, adj, cheb_K, dropout, forward_expansion):
        super(STransformer, self).__init__()

        self.register_buffer("adj", adj.float())

        self.s_cross_attention = SpatialMultiHeadCrossAttention(embed_size, heads)

        self.flow_gate = GateFusion(embed_size)
        self.speed_gate = GateFusion(embed_size)

        self.flow_norm1 = nn.LayerNorm(embed_size)
        self.flow_norm2 = nn.LayerNorm(embed_size)
        self.speed_norm1 = nn.LayerNorm(embed_size)
        self.speed_norm2 = nn.LayerNorm(embed_size)

        self.flow_ffn = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )
        self.speed_ffn = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )

        self.gcn = GCN(embed_size, embed_size * 2, embed_size, adj, cheb_K, dropout)
        self.norm_adj = nn.InstanceNorm2d(1)

        self.dropout = nn.Dropout(dropout)

        self.flow_u = nn.Linear(embed_size, embed_size)
        self.flow_g = nn.Linear(embed_size, embed_size)
        self.speed_u = nn.Linear(embed_size, embed_size)
        self.speed_g = nn.Linear(embed_size, embed_size)

    def _build_spatial_encoding(self, B, N, T, C, device):
        D_S = get_sinusoid_encoding_table(N, C).to(device)  # [N,C]
        D_S = D_S.unsqueeze(0).unsqueeze(0).expand(B, T, N, C).permute(0, 2, 1, 3)
        return D_S  # [B,N,T,C]

    def _gcn_over_time(self, x):
        # x: [B,N,T,C]
        B, N, T, C = x.shape
        device = x.device
        outputs = []

        adj = self.norm_adj(self.adj.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)

        for t in range(T):
            o = self.gcn(x[:, :, t, :], adj)   # [B,N,C]
            outputs.append(o.unsqueeze(2))     # [B,N,1,C]

        return torch.cat(outputs, dim=2).to(device)  # [B,N,T,C]

    def forward(self, flow_x, speed_x):
        # flow_x, speed_x: [B,N,T,C]
        B, N, T, C = flow_x.shape
        device = flow_x.device

        flow_pos = self._build_spatial_encoding(B, N, T, C, device)
        speed_pos = self._build_spatial_encoding(B, N, T, C, device)

        flow_gcn = self._gcn_over_time(flow_x)
        speed_gcn = self._gcn_over_time(speed_x)

        flow_q = flow_x + flow_pos
        speed_q = speed_x + speed_pos

        att_ff, att_fs, att_sf, att_ss = self.s_cross_attention(flow_q, speed_q)

        fused_flow_att = self.flow_gate(att_ff, att_fs)
        fused_speed_att = self.speed_gate(att_ss, att_sf)

        flow_tmp = self.dropout(self.flow_norm1(flow_q + fused_flow_att))
        flow_tmp = self.dropout(self.flow_norm2(flow_tmp + self.flow_ffn(flow_tmp)))

        speed_tmp = self.dropout(self.speed_norm1(speed_q + fused_speed_att))
        speed_tmp = self.dropout(self.speed_norm2(speed_tmp + self.speed_ffn(speed_tmp)))

        gate_flow = torch.sigmoid(self.flow_u(flow_tmp) + self.flow_g(flow_gcn))
        out_flow = gate_flow * flow_tmp + (1.0 - gate_flow) * flow_gcn

        gate_speed = torch.sigmoid(self.speed_u(speed_tmp) + self.speed_g(speed_gcn))
        out_speed = gate_speed * speed_tmp + (1.0 - gate_speed) * speed_gcn

        return out_flow, out_speed


class TTransformer(nn.Module):
    def __init__(self, embed_size, heads, time_num, dropout, forward_expansion):
        super(TTransformer, self).__init__()

        self.time_num = time_num
        self.t_cross_attention = TemporalMultiHeadCrossAttention(embed_size, heads)

        self.flow_gate = GateFusion(embed_size)
        self.speed_gate = GateFusion(embed_size)

        self.flow_norm1 = nn.LayerNorm(embed_size)
        self.flow_norm2 = nn.LayerNorm(embed_size)
        self.speed_norm1 = nn.LayerNorm(embed_size)
        self.speed_norm2 = nn.LayerNorm(embed_size)

        self.flow_ffn = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )
        self.speed_ffn = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )

        self.dropout = nn.Dropout(dropout)

    def _build_temporal_encoding(self, B, N, T, C, device):
        D_T = get_sinusoid_encoding_table(T, C).to(device)  # [T,C]
        D_T = D_T.unsqueeze(0).unsqueeze(0).expand(B, N, T, C)
        return D_T  # [B,N,T,C]

    def forward(self, flow_x, speed_x, t=None):
        # flow_x, speed_x: [B,N,T,C]
        B, N, T, C = flow_x.shape
        device = flow_x.device

        flow_pos = self._build_temporal_encoding(B, N, T, C, device)
        speed_pos = self._build_temporal_encoding(B, N, T, C, device)

        flow_q = flow_x + flow_pos
        speed_q = speed_x + speed_pos

        att_ff, att_fs, att_sf, att_ss = self.t_cross_attention(flow_q, speed_q)

        fused_flow_att = self.flow_gate(att_ff, att_fs)
        fused_speed_att = self.speed_gate(att_ss, att_sf)

        flow_tmp = self.dropout(self.flow_norm1(flow_q + fused_flow_att))
        flow_out = self.dropout(self.flow_norm2(flow_tmp + self.flow_ffn(flow_tmp)))

        speed_tmp = self.dropout(self.speed_norm1(speed_q + fused_speed_att))
        speed_out = self.dropout(self.speed_norm2(speed_tmp + self.speed_ffn(speed_tmp)))

        return flow_out, speed_out


class STTransformerBlock(nn.Module):
    def __init__(self, embed_size, heads, adj, time_num, cheb_K, dropout, forward_expansion):
        super(STTransformerBlock, self).__init__()
        self.STransformer = STransformer(embed_size, heads, adj, cheb_K, dropout, forward_expansion)
        self.TTransformer = TTransformer(embed_size, heads, time_num, dropout, forward_expansion)

        self.flow_depth_residual = DepthAttentionResidual(embed_size)
        self.speed_depth_residual = DepthAttentionResidual(embed_size)

    def forward(self, flow_x, speed_x, flow_history=None, speed_history=None, t=None):
        flow_s, speed_s = self.STransformer(flow_x, speed_x)
        flow_t, speed_t = self.TTransformer(flow_s, speed_s, t)

        flow_out = self.flow_depth_residual(flow_t, flow_history)
        speed_out = self.speed_depth_residual(speed_t, speed_history)

        return flow_out, speed_out


class Encoder(nn.Module):
    def __init__(
            self,
            embed_size,
            num_layers,
            heads,
            adj,
            time_num,
            device,
            forward_expansion,
            num_of_vertices,
            cheb_K,
            dropout,
    ):
        super(Encoder, self).__init__()
        self.embed_size = embed_size
        self.device = device

        self.layers = nn.ModuleList(
            [
                STTransformerBlock(
                    embed_size=embed_size,
                    heads=heads,
                    adj=adj,
                    time_num=time_num,
                    cheb_K=cheb_K,
                    dropout=dropout,
                    forward_expansion=forward_expansion
                )
                for _ in range(num_layers)
            ]
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, flow_x, speed_x, t=None):
        flow_x = self.dropout(flow_x)
        speed_x = self.dropout(speed_x)

        flow_history = [flow_x]
        speed_history = [speed_x]

        for layer in self.layers:
            flow_x, speed_x = layer(
                flow_x, speed_x,
                flow_history=flow_history,
                speed_history=speed_history,
                t=t
            )
            flow_history.append(flow_x)
            speed_history.append(speed_x)

        return flow_x, speed_x


class Transformer(nn.Module):
    def __init__(
            self,
            adj,
            embed_size,
            num_layers,
            heads,
            time_num,
            forward_expansion,
            num_of_vertices,
            cheb_K,
            dropout,
            device="cuda:0"
    ):
        super(Transformer, self).__init__()
        self.encoder = Encoder(
            embed_size=embed_size,
            num_layers=num_layers,
            heads=heads,
            adj=adj,
            time_num=time_num,
            device=device,
            forward_expansion=forward_expansion,
            num_of_vertices=num_of_vertices,
            cheb_K=cheb_K,
            dropout=dropout
        )
        self.device = device

    def forward(self, flow_src, speed_src, t=None):
        flow_enc_src, speed_enc_src = self.encoder(flow_src, speed_src, t)
        return flow_enc_src, speed_enc_src


class FS_ST_Transformer(nn.Module):
    def __init__(
            self,
            adj,
            in_channels,
            embed_size,
            time_num,
            num_layers,
            T_dim,
            output_T_dim,
            heads,
            cheb_K,
            forward_expansion,
            num_of_vertices,
            dropout=0
    ):
        super(FS_ST_Transformer, self).__init__()

        self.forward_expansion = forward_expansion
        self.T_dim = T_dim
        self.output_T_dim = output_T_dim

        # 分别给 flow / speed 独立输入投影
        self.flow_proj = nn.Conv2d(in_channels, embed_size, kernel_size=1)
        self.speed_proj = nn.Conv2d(in_channels, embed_size, kernel_size=1)

        self.Transformer = Transformer(
            adj=adj,
            embed_size=embed_size,
            num_layers=num_layers,
            heads=heads,
            time_num=time_num,
            forward_expansion=forward_expansion,
            num_of_vertices=num_of_vertices,
            cheb_K=cheb_K,
            dropout=dropout
        )

        # 分类头
        self.branch_fuse = nn.Conv3d(2, 1, kernel_size=1)
        self.time_proj = nn.Conv2d(T_dim, output_T_dim, kernel_size=1)
        self.classifier_pre = nn.Sequential(
            nn.Conv2d(embed_size, embed_size, kernel_size=1),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.classifier = nn.Conv2d(embed_size, 6, kernel_size=1)

    def forward(self, x):
        """
        x: [B, 3, N, T]
        当前保持和你原代码一致:
            flow  = channel 0
            speed = channel -2
        如果你确认 speed 实际是最后一个通道，把下面 [-2] 改成 [-1]。
        """
        flow_x = x[:, [0], :, :]    # [B,1,N,T]
        speed_x = x[:, [-2], :, :]  # [B,1,N,T]

        flow_feat = self.flow_proj(flow_x).permute(0, 2, 3, 1)   # [B,N,T,C]
        speed_feat = self.speed_proj(speed_x).permute(0, 2, 3, 1) # [B,N,T,C]

        flow_out, speed_out = self.Transformer(flow_feat, speed_feat, self.forward_expansion)

        # [B,N,T,C] -> [B,T,N,C]
        flow_out = flow_out.permute(0, 2, 1, 3)
        speed_out = speed_out.permute(0, 2, 1, 3)

        # 分支融合
        # stack -> [B,T,N,C,2]
        integration = torch.stack((flow_out, speed_out), dim=-1)
        # -> [B,2,T,N,C]
        integration = integration.permute(0, 4, 1, 2, 3)
        # -> [B,1,T,N,C]
        integration = self.branch_fuse(integration)
        # -> [B,T,N,C]
        integration = integration.squeeze(1)

        # 时间投影
        integration = torch.relu(self.time_proj(integration))      # [B,output_T,N,C]

        # 通道投影到分类 logits
        integration = integration.permute(0, 3, 2, 1)             # [B,C,N,T]
        integration = self.classifier_pre(integration)             # [B,C,N,T]
        logits = self.classifier(integration)                      # [B,6,N,T]

        return logits
