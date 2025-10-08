from typing import Tuple, Optional, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from TSMambaFL.mamba_ssm import Mamba_rc as Mamba

def build_channel_pos(D: int, d_model: int, device, out_dtype):
    f32 = torch.float32
    idx = torch.arange(D, device=device, dtype=f32).unsqueeze(-1)  # [D,1]
    freqs = 1.0 / (10000 ** (torch.arange(0, d_model, 2, device=device, dtype=f32) / float(d_model)))
    pe = torch.zeros(D, d_model, device=device, dtype=f32)
    pe[:, 0::2] = torch.sin(idx * freqs)
    pe[:, 1::2] = torch.cos(idx * freqs)
    return pe.to(out_dtype)  # [D, d_model]

def _init_freq_bias(ssm_module: nn.Module, alpha: float = 1.0):
    if not isinstance(alpha, (int, float)) or abs(alpha - 1.0) < 1e-8:
        return
    with torch.no_grad():
        for n, p in ssm_module.named_parameters():
            if "A_log" in n and p is not None and torch.is_floating_point(p):
                p.mul_(float(alpha))

class LocalTimeMambaPatch(nn.Module):
    def __init__(
        self,
        in_ch: int,
        patch_len: int = 8,
        patch_stride: Optional[int] = None,
        d_model: int = 64,
        d_state: int = 8,
        d_conv: int = 2,
        expand: int = 2,
        pred_len: int = 96,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert in_ch in (1, 2)
        self.in_ch = int(in_ch)
        self.P = int(patch_len)
        self.S = int(patch_stride) if patch_stride is not None else max(1, self.P // 2)

        self.proj_in = nn.Linear(self.in_ch * self.P, d_model)
        self.ssm = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.drop = nn.Dropout(float(dropout))
        self.pool_attn = nn.Linear(d_model, 1, bias=False)
        self.proj_out = nn.Linear(d_model, pred_len)

    def _patchify(self, z: torch.Tensor) -> torch.Tensor:
        N, S, C = z.shape
        z = z.transpose(1, 2).unsqueeze(-1) 
        patches = F.unfold(z, kernel_size=(self.P, 1), stride=(self.S, 1)) 
        patches = patches.transpose(1, 2) 
        return patches

    def forward(self, residual: torch.Tensor, x_norm: torch.Tensor, local_input: str) -> torch.Tensor:
        B, S, D = residual.shape
        if local_input == "concat":
            z = torch.stack([x_norm, residual], dim=-1) 
        else:
            z = residual.unsqueeze(-1)              

        z = z.permute(0, 2, 1, 3).contiguous().view(B * D, S, self.in_ch)  

        patches = self._patchify(z)                 
        h = self.proj_in(patches)                 
        h = self.ssm(h)                          

        alpha = torch.softmax(self.pool_attn(h), dim=1)  
        h_rep = (alpha * h).sum(dim=1)                 

        y = self.proj_out(self.drop(h_rep))          
        return y.view(B, D, -1).transpose(1, 2)     

class ResMambaTP(nn.Module):
    def __init__(self, configs):
        super().__init__()

        self.seq_len  = int(getattr(configs, "seq_len", 96))
        self.pred_len = int(getattr(configs, "pred_len", 96))
        self.d_model  = int(getattr(configs, "d_model", 128))
        self.use_norm = bool(getattr(configs, "use_norm", True))
        self.affine_norm = bool(getattr(configs, "affine_norm", True))

        if self.affine_norm:
            self.revin_gamma = nn.Parameter(torch.ones(1, 1, 1))
            self.revin_beta  = nn.Parameter(torch.zeros(1, 1, 1))
        else:
            self.register_buffer("revin_gamma", torch.ones(1,1,1), persistent=False)
            self.register_buffer("revin_beta",  torch.zeros(1,1,1), persistent=False)

        self.input_proj = nn.Conv1d(
            in_channels=self.seq_len,
            out_channels=self.d_model,
            kernel_size=1,
            bias=True,
        )
        self.global_ssm = Mamba(
            d_model=self.d_model,
            d_state=int(getattr(configs, "d_state", 16)),
            d_conv=int(getattr(configs, "d_conv", 4)),
            expand=int(getattr(configs, "expand", 2)),
        )
        self.shared_ln = nn.LayerNorm(self.d_model)
        self.use_channel_pe = bool(getattr(configs, "use_channel_pe", True))

        self.global_backcast = nn.Linear(self.d_model, self.seq_len)  
        self.global_forecast = nn.Linear(self.d_model, self.pred_len)

        self.local_mode   = "mamba_patch"
        self.local_input  = str(getattr(configs, "local_input", "residual")).lower() 
        assert self.local_input in ("residual", "concat")

        self.detach_residual = bool(getattr(configs, "detach_residual", True))
        self.local_d_model = int(getattr(configs, "local_d_model", 64))
        self.local_d_state = int(getattr(configs, "local_d_state", 8))
        self.local_d_conv  = int(getattr(configs, "local_d_conv", 2))
        self.local_expand  = int(getattr(configs, "local_expand", 2))
        self.local_dropout = float(getattr(configs, "local_dropout", 0.0))

        self.local_patch_len    = int(getattr(configs, "local_patch_len", 8))
        self.local_patch_stride = int(getattr(configs, "local_patch_stride", 0)) or None

        in_ch = 2 if self.local_input == "concat" else 1
        self.local_patch_mamba = LocalTimeMambaPatch(
            in_ch=in_ch,
            patch_len=self.local_patch_len,
            patch_stride=self.local_patch_stride,
            d_model=self.local_d_model,
            d_state=self.local_d_state,
            d_conv=self.local_d_conv,
            expand=self.local_expand,
            pred_len=self.pred_len,
            dropout=self.local_dropout,
        )

        self.gate_mlp = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )
        gate_bias = float(getattr(configs, "gate_init_bias", -2.0)) 
        nn.init.constant_(self.gate_mlp[2].bias, gate_bias)

        self.return_aux = bool(getattr(configs, "return_aux", False))
        self.alpha_global = float(getattr(configs, "alpha_global", 1.0))
        self.alpha_local  = float(getattr(configs, "alpha_local", 1.0))
        _init_freq_bias(self.global_ssm, self.alpha_global)
        _init_freq_bias(self.local_patch_mamba.ssm, self.alpha_local)

    def global_state_dict(self):
        keys = [
            "input_proj", "global_ssm", "shared_ln",
            "global_backcast", "global_forecast",
            "revin_gamma", "revin_beta"
        ]
        sd = self.state_dict()
        return {k: v for k, v in sd.items() if any(k.startswith(n) for n in keys)}

    def load_global_state_dict(self, gsd, strict: bool = False):
        self.load_state_dict(gsd, strict=False)

    def _global_named_params_sorted(self):
        gsd = self.global_state_dict()
        return [(k, gsd[k]) for k in sorted(gsd.keys())]

    def get_global_parameters(self) -> List[np.ndarray]:
        return [p.detach().cpu().numpy() for _, p in self._global_named_params_sorted()]

    def set_global_parameters(self, weights: List[np.ndarray]):
        named = self._global_named_params_sorted()
        assert len(weights) == len(named), f"weights len {len(weights)} != {len(named)}"
        with torch.no_grad():
            for (name, param), w in zip(named, weights):
                t = torch.from_numpy(w).to(param.device, dtype=param.dtype)
                param.copy_(t)

    def forward(
        self,
        x_enc: torch.Tensor,        
        x_mark_enc: torch.Tensor = None, 
        x_dec: torch.Tensor = None,   
        x_mark_dec: torch.Tensor = None,
        train: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forecast(x_enc, train=train)

    def forecast(self, x_enc: torch.Tensor, train: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S, D = x_enc.shape
        assert S == self.seq_len, f"seq_len mismatch: got {S}, expect {self.seq_len}"
        dev, dt = x_enc.device, x_enc.dtype

        if self.use_norm:
            means = x_enc.mean(dim=1, keepdim=True)                    
            stdev = x_enc.std(dim=1, keepdim=True).clamp_min(1e-5)    
            x_norm = (x_enc - means) / stdev
            x_norm = x_norm * self.revin_gamma + self.revin_beta
        else:
            x_norm = x_enc
            means = torch.zeros_like(x_enc[:, :1, :])
            stdev = torch.ones_like(x_enc[:, :1, :])

        x_proj = self.input_proj(x_norm)                         
        h_seq  = x_proj.permute(0, 2, 1)                        
        if self.use_channel_pe:
            pe = build_channel_pos(D, self.d_model, dev, h_seq.dtype)  
            h_seq = h_seq + pe.unsqueeze(0)
        h_seq  = self.global_ssm(h_seq)                           
        h_seq  = self.shared_ln(h_seq)                           

        backcast    = self.global_backcast(h_seq).permute(0, 2, 1)   
        global_pred = self.global_forecast(h_seq).permute(0, 2, 1)   

        residual = x_norm - backcast
        if self.detach_residual:
            residual = residual.detach()

        local_pred = self.local_patch_mamba(residual, x_norm, self.local_input) 

        mu_x, sd_x = x_norm.mean(dim=1), x_norm.std(dim=1).clamp_min(1e-6)    
        mu_r, sd_r = residual.mean(dim=1), residual.std(dim=1).clamp_min(1e-6) 
        feats = torch.stack([mu_x, sd_x, mu_r, sd_r], dim=-1)                  
        g = self.gate_mlp(feats).squeeze(-1).unsqueeze(1)                  

        y_norm = (1.0 - g) * global_pred + g * local_pred      

        if self.use_norm:
            def _denorm(z):
                return ((z - self.revin_beta) / (self.revin_gamma + 1e-6)) * stdev + means
            y = _denorm(y_norm)
            g_out = _denorm(global_pred)
            l_out = _denorm(local_pred)
            backcast_out = _denorm(backcast)
        else:
            y = y_norm
            g_out = global_pred
            l_out = local_pred
            backcast_out = backcast

        loss_reg = torch.tensor(0.0, device=dev, dtype=dt)

        if self.return_aux:
            aux = {
                "global_pred": g_out,    
                "local_pred":  l_out,     
                "gate":        g,       
                "backcast":    backcast_out 
            }
            if getattr(self, "output_attention", False):
                return (y, None), loss_reg, aux
            else:
                return y, loss_reg, aux

        if getattr(self, "output_attention", False):
            return (y, None), loss_reg
        else:
            return y, loss_reg


Model = ResMambaTP



def _dominant_patch_len(y_true: torch.Tensor, delta_max: int = 48):
    B, H, D = y_true.shape
    sig = y_true.mean(dim=2)                          
    spec = torch.fft.rfft(sig, dim=1).abs()             
    spec[:, 0] = 0                                      
    idx = spec.argmax(dim=1).clamp(min=1)              
    period = (H / idx.float()).clamp(min=2.0)            
    P = torch.floor(period / 2).int().clamp(min=2, max=delta_max)
    P_val = int(P.median().item())                       
    S = max(1, P_val // 2)
    return P_val, S

def _unfold_time(x: torch.Tensor, P: int, S: int) -> torch.Tensor:
    B, H, D = x.shape
    x = x.permute(0, 2, 1).unsqueeze(-1)                  
    patches = F.unfold(x, kernel_size=(P, 1), stride=(S, 1))  
    patches = patches.view(B, D, P, -1).permute(0, 1, 3, 2)  
    return patches

@torch.no_grad()
def _safe_softmax(x: torch.Tensor, dim: int, tau: float = 1.0, eps: float = 1e-6):
    x = x / max(tau, eps)
    x = x - x.max(dim=dim, keepdim=True).values
    return torch.softmax(x, dim=dim)

def patch_structural_loss(
    y_true: torch.Tensor, y_pred: torch.Tensor, delta_max: int = 48, eps: float = 1e-6, tau: float = 1.0
):

    B, H, D = y_true.shape
    P, S = _dominant_patch_len(y_true, delta_max=delta_max)
    Yp  = _unfold_time(y_true, P, S)  
    Yhp = _unfold_time(y_pred, P, S)

    yt = Yp - Yp.mean(dim=-1, keepdim=True)
    yh = Yhp - Yhp.mean(dim=-1, keepdim=True)
    num = (yt * yh).sum(dim=-1)
    den = torch.sqrt((yt.pow(2).sum(dim=-1) + eps) * (yh.pow(2).sum(dim=-1) + eps))
    pcc = (num / den).clamp(-1 + eps, 1 - eps)
    L_corr = (1.0 - pcc).mean()

    py = _safe_softmax(Yp, dim=-1, tau=tau, eps=eps)
    ph = _safe_softmax(Yhp, dim=-1, tau=tau, eps=eps)
    L_var = (py * (py.clamp_min(eps).log() - ph.clamp_min(eps).log())).sum(dim=-1).mean()

    my = Yp.mean(dim=-1)
    mh = Yhp.mean(dim=-1)
    L_mean = (my - mh).abs().mean()

    L_ps = L_corr + L_var + L_mean
    return L_ps, (L_corr, L_var, L_mean)
