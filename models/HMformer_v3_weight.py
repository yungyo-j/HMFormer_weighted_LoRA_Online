import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange
from math import sqrt, log
import matplotlib.pyplot as plt

from embed import DataEmbedding_wo_time

import random

def l2norm(t):
    return F.normalize(t, dim = -1)

def precompute_freqs_cis(dim: int, seq_len: int, theta: float = 10000.0):

    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    # t = [0, 1,..., seq_len-1]
    t = torch.arange(seq_len, device=freqs.device)
    # freqs.shape = [seq_len, dim // 2]
    freqs = torch.outer(t, freqs).float()  # m * \theta


    # freqs = [x, y]
    # freqs_cis = [cos(x) + sin(x)i, cos(y) + sin(y)i]
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis



def apply_rotary_emb(
        xq: torch.Tensor,
        xk: torch.Tensor,
        freqs_cis: torch.Tensor,
) :
    # xq.shape = [batch_size, seq_len, dim]
    # xq_.shape = [batch_size, seq_len, dim // 2, 2]
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 2)


    xq_ = torch.view_as_complex(xq_)
    xk_ = torch.view_as_complex(xk_)


    # xq_out.shape = [batch_size, seq_len, dim]
    freqs_cis = freqs_cis.to(xq_.device)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(2)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(2)
    return xq_out.type_as(xq), xk_out.type_as(xk)

class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None,patch_n=65):
        super(AttentionLayer, self).__init__()
        
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads
        number=(patch_n+1)//2
        self.freqs_cis = precompute_freqs_cis(d_model, number * 2)
    def forward(self, queries, keys, values, attn_mask, attn_bias,enc_rope=1):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        
        queries = self.query_projection(queries)
        keys = self.key_projection(keys)
        if enc_rope==1:
            queries, keys = apply_rotary_emb(queries, keys, freqs_cis=self.freqs_cis)
        queries = queries.view(B, L, H, -1)
        keys = keys.view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out, attn = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask,
            attn_bias
        )
        out = out.view(B, L, -1)

        return self.out_projection(out), attn

class FullAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1,
                 output_attention=False, configs=None,
                 attn_scale_init=20):
        super(FullAttention, self).__init__()
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

        self.enc_in = configs.enc_in
       
        self.scale = scale

    def forward(self, queries, keys, values, attn_mask, attn_bias):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)
        
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)
            scores.masked_fill_(attn_mask.mask, -np.inf)

        if attn_bias is not None:
            attn_bias = attn_bias.permute(0, 3, 1, 2)
            A = self.dropout(torch.softmax(scores * scale + attn_bias, dim=-1))
        else:
            A = self.dropout(torch.softmax(scores * scale, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return (V.contiguous(), A)
        else:
            return (V.contiguous(), None)

class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.BatchNorm1d(d_model)
        self.norm2 = nn.BatchNorm1d(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None, attn_bias=None,enc_rope=1):
        new_x, attn = self.attention(
            x, x, x,
            attn_mask=attn_mask,
            attn_bias=attn_bias,enc_rope=enc_rope
        )
        x = x + self.dropout(new_x)
        y = x = self.norm1(x.permute(0, 2, 1)).permute(0, 2, 1)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        y = x + y
        y = self.norm2(y.permute(0, 2, 1)).permute(0, 2, 1)
        return y, attn

class Encoder(nn.Module):
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(conv_layers) if conv_layers is not None else None
        self.norm = norm_layer

    def forward(self, x, attn_mask=None, attn_bias=None,enc_rope=0):
        # x [B, L, D]
        attns = []
        if self.conv_layers is not None:
            for attn_layer, conv_layer in zip(self.attn_layers, self.conv_layers):
                x, attn = attn_layer(x, attn_mask=attn_mask,enc_rope=enc_rope)
                x = conv_layer(x)
                attns.append(attn)
            x, attn = self.attn_layers[-1](x)
            attns.append(attn)
        else:
            for attn_layer in self.attn_layers:
                x, attn = attn_layer(x, attn_mask=attn_mask, attn_bias=attn_bias,enc_rope=enc_rope)
                attns.append(attn)

        if self.norm is not None:
            # x = self.norm(x)
            x = self.norm(x.permute(0, 2, 1)).permute(0, 2, 1)

        return x, attns

class HMformer(nn.Module):
    """
    Vanilla Transformer with O(L^2) complexity
    """
    def __init__(self, configs, device=0):
        super(HMformer, self).__init__()

        self.enc_in = configs.enc_in
        self.patch_size = configs.patch_size
        self.stride = configs.stride
        self.patch_num = (configs.seq_len - self.patch_size) // self.stride + 1
        self.patch_num += 1
        self.f=configs.fusion
        #self.padding_patch_layer_2 = nn.ReplicationPad1d((0, self.stride))
        self.label_len = configs.label_len
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = True if configs.ifatten == 1 else False
        self.num_heads = configs.n_heads
        self.factor = 3
        self.activation = 'gelu'

        self.d_model = configs.d_model
        self.padding_patch_layers=nn.ModuleList()
        self.enc_embeddings=nn.ModuleList()
        self.encoders=nn.ModuleList()
        self.convs=nn.ModuleList()
        self.projs=nn.ModuleList()
        for i in range(self.f):
            self.padding_patch_layers.append(nn.ReplicationPad1d((0, self.stride*(2**i))))
            self.enc_embeddings.append(DataEmbedding_wo_time(self.patch_size*(2**i),
                                            configs.d_model*(2**i), configs.embed, configs.freq, configs.dropout))
            self.encoders.append(Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, self.factor, attention_dropout=configs.dropout,
                                      output_attention=self.output_attention,
                                      configs=configs),
                                      configs.d_model*(2**i), configs.n_heads,patch_n=self.patch_num/(2**i)),
                    configs.d_model*(2**i),
                    configs.d_ff*(2**i),
                    dropout=configs.dropout,
                    activation=self.activation,

                ) for l in range(configs.e_layers)
            ],
            # norm_layer=torch.nn.LayerNorm(configs.d_model)
            norm_layer=torch.nn.BatchNorm1d(configs.d_model*(2**i))
            ))
            self.projs.append(nn.Linear(configs.d_model * self.patch_num, configs.pred_len, bias=True))
            if i!=self.f-1:
                self.convs.append(nn.Conv1d(in_channels=configs.d_model*(2**i), out_channels=configs.d_model*(2**(i+1)), kernel_size=2, stride=2))







        # branch 예측값을 합칠 때의 가중치 (configs.branch_weight)
        #   'none'    : 원본과 동일한 단순 합산 (기본값)
        #   'softmax' : w = softmax(logit), logit 0 으로 초기화 → 처음에는 모두 1/K, 합은 항상 1
        #   'free'    : w 를 직접 학습 (∂L/∂w, 제약 없음 → 0·음수 가능)
        #   'nonneg'  : w 를 직접 학습 (∂L/∂w), 제약은 w ≥ 0 만 (합 제약 없음)
        #               → w 업데이트 후 project_branch_weights() 로 음수를 0 으로 되돌림
        #   free·nonneg 초기값 configs.branch_weight_init:
        #       '1'(단순 합산과 동일) / 'k2'(앞 두 branch 1, 나머지 0 → K=2 와 같은 식에서 시작) / '1,1,0,0' 처럼 K 개
        self.branch_weight = getattr(configs, 'branch_weight', 'none')
        if self.branch_weight == 'softmax':
            self.branch_logits = nn.Parameter(torch.zeros(self.f))
        elif self.branch_weight in ('free', 'nonneg'):
            self.branch_w = nn.Parameter(self._parse_init(getattr(configs, 'branch_weight_init', None)))
        elif self.branch_weight != 'none':
            raise ValueError(f"unknown branch_weight: {self.branch_weight}")

        self.reset_branch_stats()
        self.cnt = 0

    def _parse_init(self, init):
        """'1' → [1]*K, '0.5' → [0.5]*K, 'k2' → [1, 1, 0, ..., 0], '1,1,0,0' → 그대로 (개수는 K 와 같아야 함)"""
        if init is None or str(init).strip() == "":
            return torch.ones(self.f)
        if str(init).strip().lower() == "k2":
            return torch.tensor([1.0 if k < 2 else 0.0 for k in range(self.f)])
        vals = [float(v) for v in str(init).split(",") if v.strip()]
        if len(vals) == 1:
            vals = vals * self.f
        if len(vals) != self.f:
            raise ValueError(f"branch_weight_init 개수({len(vals)})가 K({self.f})와 다릅니다: {init}")
        if self.branch_weight == 'nonneg' and min(vals) < 0:
            raise ValueError(f"nonneg 모드에서는 초기값이 0 이상이어야 합니다: {init}")
        return torch.tensor(vals, dtype=torch.float32)

    def project_branch_weights(self):
        """nonneg 모드: w 업데이트 직후 호출, 음수가 된 w 를 0 으로 되돌림 (w ≥ 0)"""
        if self.branch_weight == 'nonneg':
            with torch.no_grad():
                self.branch_w.clamp_(min=0.0)

    def branch_parameters(self):
        """가중치 w (또는 softmax 로짓) 파라미터 목록"""
        return [p for n, p in self.named_parameters() if n.startswith('branch_')]

    def backbone_parameters(self):
        """w 를 제외한 나머지 모델 파라미터 Θ 목록"""
        return [p for n, p in self.named_parameters() if not n.startswith('branch_')]

    def get_branch_weights(self):
        """branch 별 가중치 (길이 K). 'none' 이면 None."""
        if self.branch_weight == 'softmax':
            return torch.softmax(self.branch_logits, dim=0)
        if self.branch_weight in ('free', 'nonneg'):
            return self.branch_w
        return None

    def load_branch_weights(self, w, trainable=True):
        """저장해 둔 가중치(예: best_branch_weights.json 의 weights_mean, 또는 데이터셋 평균 w̄)로 설정.
        trainable=False 면 고정(방안 1), True 면 이 값을 초기값으로 다시 학습(방안 2)."""
        w = torch.as_tensor(w, dtype=torch.float32)
        if w.numel() != self.f:
            raise ValueError(f"가중치 개수({w.numel()})가 K({self.f})와 다릅니다")
        if self.branch_weight == 'softmax':
            param, value = self.branch_logits, torch.log(w / w.sum())   # softmax(log w) = w
        elif self.branch_weight in ('free', 'nonneg'):
            param, value = self.branch_w, (w.clamp(min=0.0) if self.branch_weight == 'nonneg' else w)
        else:
            raise ValueError("branch_weight 가 'softmax', 'free', 'nonneg' 일 때만 가중치를 불러올 수 있습니다")
        with torch.no_grad():
            param.copy_(value.to(param.device))
        param.requires_grad_(trainable)

    # ---- branch 별 실제 기여도 기록 (평가 모드에서만, 출력에는 영향 없음) ----
    # 기여도 = 시계열 하나(샘플×채널)마다 ‖w_k · ŷ_k‖₂ (예측 구간 F 전체에 대한 L2 norm, 정규화된 값 기준)의 평균
    def reset_branch_stats(self):
        self._bnorm_sum = torch.zeros(self.f, dtype=torch.float64)
        self._bnorm_cnt = 0

    def get_branch_stats(self):
        """{'weight': [w_k], 'norm': [평균 ‖w_k·ŷ_k‖], 'share': [norm 비율(%)]}"""
        w = self.get_branch_weights()
        w = [1.0] * self.f if w is None else w.detach().cpu().tolist()
        if self._bnorm_cnt == 0:
            return {'weight': w, 'norm': None, 'share': None}
        norm = (self._bnorm_sum / self._bnorm_cnt).tolist()
        tot = sum(norm)
        return {'weight': w, 'norm': norm, 'share': [100.0 * v / tot for v in norm]}

    def forward(self, x_enc, itr):
        B, L, M = x_enc.shape

        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False)+ 1e-5).detach() 
        x_enc /= stdev
        x_con_temp=[]
        x_out_temp=[]
        attnss=[]
        x_enc = rearrange(x_enc, 'b l m -> b m l')
        for i in range(self.f):
            x_enc_temp = self.padding_patch_layers[i](x_enc)
            x_enc_temp = x_enc_temp.unfold(dimension=-1, size=self.patch_size*(2**i), step=self.stride*(2**i))
            x_enc_temp = rearrange(x_enc_temp, 'b m n p -> (b m) n p')

            x_enc_temp = self.enc_embeddings[i](x_enc_temp).reshape(-1,x_enc_temp.shape[1],self.d_model*(2**i))
            if i!=0:
                x_enc_temp = x_enc_temp+x_con_temp[i-1]

            enc_out, attns = self.encoders[i]( x_enc_temp , attn_mask=None)
            attnss.append(attns)
            x_out_temp.append(self.projs[i](enc_out[:, :, :].reshape(B * M, -1)))
            if i!=self.f-1:
                x_con_temp.append(self.convs[i](enc_out.permute(0, 2, 1)).permute(0, 2, 1))



        w = self.get_branch_weights()
        stacked = torch.stack(x_out_temp, dim=0)                 # [K, B*M, F]
        if w is not None:   # ŷ = Σ_k w_k · ŷ_k
            stacked = w.view(-1, 1, 1) * stacked
        enc_out = torch.sum(stacked, dim=0)
        if not self.training:   # 평가(검증/테스트) 중에만 branch 기여도 누적
            with torch.no_grad():
                self._bnorm_sum += stacked.norm(dim=2).sum(dim=1).double().cpu()
                self._bnorm_cnt += stacked.shape[1]
        enc_out = rearrange(enc_out, '(b m) l -> b l m', m=M)

        # revin
        enc_out = enc_out[:, -self.pred_len:, :]
        enc_out = enc_out * stdev
        enc_out = enc_out + means


        if self.output_attention:
            return enc_out, attnss
        else:
            return enc_out  # [B, L, D]

