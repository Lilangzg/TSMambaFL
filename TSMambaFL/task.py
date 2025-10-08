# TSMambaFL/task.py
from __future__ import annotations
from collections import OrderedDict
from types import SimpleNamespace
from typing import List, Tuple, Dict, Iterable, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.nn.parameter import UninitializedParameter
from torch.utils.data import DataLoader, Subset
from TSMambaFL.data_provider.data_factory import data_provider

def _base_ds(ds):
    return ds.dataset if isinstance(ds, Subset) else ds

def tensor_signature(arrs: List[np.ndarray]) -> Dict[str, object]:
    n = len(arrs)
    total_elems = int(sum(a.size for a in arrs))
    head = arrs[0].ravel()[:4] if n > 0 else np.array([], dtype=np.float32)
    sig = float(np.abs(head).sum()) if head.size > 0 else 0.0
    return {"n": n, "elems": total_elems, "head_sig": round(sig, 6)}

def _state_items_without_lazy(sd: "OrderedDict[str, torch.Tensor]") -> List[Tuple[str, torch.Tensor]]:
    items: List[Tuple[str, torch.Tensor]] = []
    for k, v in sd.items():
        if isinstance(v, UninitializedParameter):
            continue
        items.append((k, v))
    return items

def get_weights(net: nn.Module) -> List[np.ndarray]:
    sd = net.state_dict()
    blobs = [t.detach().cpu().numpy() for _, t in _state_items_without_lazy(sd)]
    return blobs

def set_weights(net: nn.Module, parameters: List[np.ndarray]) -> None:
    curr_sd = net.state_dict()
    keys = [k for k, _ in _state_items_without_lazy(curr_sd)]

    if len(parameters) != len(keys):
        extra = max(0, len(parameters) - len(keys))
        miss  = max(0, len(keys) - len(parameters))
        print(
            f"[WARN] set_weights: expected {len(keys)} arrays, got {len(parameters)} "
            f"(extra={extra}, missing={miss}). "
            "Extra arrays will be ignored; missing keys keep old values."
        )

    new_sd: Dict[str, torch.Tensor] = {}
    for k, np_val in zip(keys, parameters): 
        ref = curr_sd[k]
        new_sd[k] = torch.as_tensor(np_val, dtype=ref.dtype)
    net.load_state_dict(new_sd, strict=False)

def get_global_weights(net: nn.Module) -> List[np.ndarray]:
    if not hasattr(net, "global_ssm"):
        raise AttributeError("Model has no attribute 'global_ssm' for global aggregation.")
    sd = net.global_ssm.state_dict()
    return [t.detach().cpu().numpy() for _, t in _state_items_without_lazy(sd)]

def set_global_weights(net: nn.Module, weights: List[np.ndarray]) -> None:
    if not hasattr(net, "global_ssm"):
        raise AttributeError("Model has no attribute 'global_ssm' for global aggregation.")
    own = net.global_ssm.state_dict()
    keys = [k for k, _ in _state_items_without_lazy(own)]

    if len(weights) != len(keys):
        raise ValueError(f"set_global_weights: expected {len(keys)} arrays, got {len(weights)}")

    new_sd: Dict[str, torch.Tensor] = {}
    for k, np_val in zip(keys, weights):
        ref = own[k]
        new_sd[k] = torch.as_tensor(np_val, dtype=ref.dtype)
    net.global_ssm.load_state_dict(new_sd, strict=True)

def get_global_ln_weights(net: nn.Module) -> List[np.ndarray]:
    if not hasattr(net, "shared_ln"):
        raise AttributeError("global_ln requires model.shared_ln to exist.")
    if not hasattr(net, "global_ssm"):
        raise AttributeError("global_ln requires model.global_ssm to exist.")

    blobs: List[np.ndarray] = []
    for _, t in _state_items_without_lazy(net.shared_ln.state_dict()):
        blobs.append(t.detach().cpu().numpy())
    for _, t in _state_items_without_lazy(net.global_ssm.state_dict()):
        blobs.append(t.detach().cpu().numpy())
    return blobs

def set_global_ln_weights(net: nn.Module, weights: List[np.ndarray]) -> None:
    if not hasattr(net, "shared_ln"):
        raise AttributeError("global_ln requires model.shared_ln to exist.")
    if not hasattr(net, "global_ssm"):
        raise AttributeError("global_ln requires model.global_ssm to exist.")
    
    sd_ln  = net.shared_ln.state_dict()
    sd_ssm = net.global_ssm.state_dict()
    need_ln  = len([1 for _ in _state_items_without_lazy(sd_ln)])
    need_ssm = len([1 for _ in _state_items_without_lazy(sd_ssm)])
    need_tot = need_ln + need_ssm

    if len(weights) != need_tot:
        raise ValueError(
            f"set_global_ln_weights: expected {need_tot} arrays (shared_ln={need_ln}, global_ssm={need_ssm}), "
            f"got {len(weights)}"
        )

    idx = 0
    new_ln: Dict[str, torch.Tensor] = {}
    for k, ref in _state_items_without_lazy(sd_ln):
        new_ln[k] = torch.as_tensor(weights[idx], dtype=ref.dtype); idx += 1
    net.shared_ln.load_state_dict(new_ln, strict=True)

    new_ssm: Dict[str, torch.Tensor] = {}
    for k, ref in _state_items_without_lazy(sd_ssm):
        new_ssm[k] = torch.as_tensor(weights[idx], dtype=ref.dtype); idx += 1
    net.global_ssm.load_state_dict(new_ssm, strict=True)

def _iter_params_from_module(mod: nn.Module):
    for _, t in _state_items_without_lazy(mod.state_dict()):
        yield t

def get_global_all_weights(net: nn.Module) -> List[np.ndarray]:
    required = ["input_proj", "global_ssm", "shared_ln"]
    missing = [n for n in required if not hasattr(net, n)]
    if missing:
        raise AttributeError(
            f"global_all requires PRMamba-like model. Missing modules: {missing}. "
            "Make sure you're using TSMambaFL/models/PRMamba.py (Model = PRMamba)."
        )
    blobs: List[np.ndarray] = []
    for name in required:
        mod = getattr(net, name)
        for t in _iter_params_from_module(mod):
            blobs.append(t.detach().cpu().numpy())
    return blobs


def set_global_all_weights(net: nn.Module, weights: List[np.ndarray]) -> None:
    required = ["input_proj", "global_ssm", "shared_ln"]
    missing = [n for n in required if not hasattr(net, n)]
    if missing:
        raise AttributeError(
            f"global_all requires PRMamba-like model. Missing modules: {missing}. "
            "Make sure you're using TSMambaFL/models/PRMamba.py (Model = PRMamba)."
        )
    idx = 0
    for name in required:
        mod = getattr(net, name)
        own_sd = mod.state_dict()
        new_sd: Dict[str, torch.Tensor] = {}
        for k, ref in _state_items_without_lazy(own_sd):
            if idx >= len(weights):
                raise ValueError("set_global_all_weights: incoming weights are fewer than expected.")
            new_sd[k] = torch.as_tensor(weights[idx], dtype=ref.dtype)
            idx += 1
        mod.load_state_dict(new_sd, strict=True)

    if idx != len(weights):
        raise ValueError(
            f"set_global_all_weights: received {len(weights)} arrays but consumed {idx}. "
            "Check the aggregator and model version alignment."
        )

def load_data(
    partition_id: int,
    num_partitions: int,
    batch_size: int,
    seq_len: int,
    pred_len: int,
    data: str,
    root_path: str,
    data_path: str,
    *,
    label_len: Optional[int] = None,
    features: str = "M",
    target: str = "OT",
    freq: str = "h",
    num_workers: int = 4,
    embed: str = "timeF",
    use_gpu: bool = True,
    scale: bool = False, 
) -> Tuple[DataLoader, DataLoader]:
    args = {
        "partition-id": partition_id,
        "num-partitions": num_partitions,
        "data": data,
        "root_path": root_path,
        "data_path": data_path,
        "seq_len": seq_len,
        "label_len": 48 if label_len is None else int(label_len),
        "pred_len": pred_len,
        "features": features,
        "target": target,
        "freq": freq,
        "batch_size": batch_size,
        "num_workers": int(num_workers),
        "embed": embed,
        "use_gpu": bool(use_gpu),
        "scale": bool(scale),
    }
    args_ns = SimpleNamespace(**args)
    _, trainloader = data_provider(args_ns, flag="train")
    _, valloader   = data_provider(args_ns, flag="val")
    print(f"[Client {partition_id}/{num_partitions}] train dataset length = {len(trainloader.dataset)}")
    return trainloader, valloader

def warmup_lazy_modules(net, trainloader, device):
    net.to(device).eval()
    with torch.no_grad():
        try:
            batch_x, batch_y, batch_x_mark, batch_y_mark = next(iter(trainloader))
        except StopIteration:
            print("[warmup] trainloader empty, skip")
            return

        ds0 = _base_ds(trainloader.dataset)
        label_len = int(getattr(ds0, "label_len", 48))
        pred_len  = int(getattr(ds0, "pred_len",  96))

        batch_x = batch_x.float().to(device, non_blocking=True)
        batch_y = batch_y.float().to(device, non_blocking=True) if batch_y is not None else None
        if batch_x_mark is not None:
            batch_x_mark = batch_x_mark.float().to(device, non_blocking=True)
        if batch_y_mark is not None:
            batch_y_mark = batch_y_mark.float().to(device, non_blocking=True)

        dec_inp = None
        if batch_y is not None:
            dec_tail = batch_y.new_zeros(batch_y.size(0), pred_len, batch_y.size(2))
            dec_inp  = torch.cat([batch_y[:, :label_len, :], dec_tail], dim=1)

        try:
            _ = net(batch_x, batch_x_mark, dec_inp, batch_y_mark, train=False)
        except TypeError:
            _ = net.forecast(batch_x, train=False) if hasattr(net, "forecast") else net(batch_x, None, None, None, train=False)
