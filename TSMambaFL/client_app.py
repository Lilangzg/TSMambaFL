# TSMambaFL/client_app.py
import os
import math
import importlib
import logging
from types import SimpleNamespace
from typing import Callable, Dict, Tuple, Any, List
import socket, datetime

import numpy as np
import torch
import torch.nn as nn
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context

torch.backends.cuda.matmul.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass

from TSMambaFL.task import (
    load_data,
    warmup_lazy_modules,
    get_weights, set_weights,
    get_global_weights, set_global_weights,
    get_global_all_weights, set_global_all_weights,
    get_global_ln_weights, set_global_ln_weights,
)
from TSMambaFL.experiments.exp_long_term_forecasting_SL import Exp_Long_Term_Forecast
from TSMambaFL.utils.metrics import metric

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
_handler = logging.StreamHandler()
_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(_handler)

class EMA:
    def __init__(self, model, decay=0.999, include_keys=("input_proj","global_ssm","shared_ln",
                                                         "global_backcast","global_forecast",
                                                         "revin_gamma","revin_beta")):
        self.decay = float(decay)
        self.include = tuple(include_keys)
        self.shadow = {}
        self.backup = None
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and any(k in n for k in self.include):
                    self.shadow[n] = p.detach().float().clone()

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    def store(self, model):
        self.backup = {k: v.clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def copy_to(self, model):
        msd = model.state_dict()
        for n, v in self.shadow.items():
            if n in msd and msd[n].shape == v.shape:
                msd[n].copy_(v.to(msd[n].dtype))

    def restore(self, model):
        if self.backup is not None:
            model.load_state_dict(self.backup)
            self.backup = None

def _param_io(agg_mode: str):
    m = str(agg_mode).lower()
    if m == "global_all":
        return get_global_all_weights, set_global_all_weights
    elif m == "global_ln":
        return get_global_ln_weights, set_global_ln_weights
    elif m == "global":
        return get_global_weights, set_global_weights
    elif m == "full":
        return get_weights, set_weights
    elif m in ("local", "none"):
        return (lambda net: []), (lambda net, ws: None)
    else:
        raise ValueError(f"Unknown aggregation_mode={agg_mode}")

def _read_map(prefix: str, rc: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in rc.items():
        if k.startswith(prefix + "."):
            out[k.split(".", 1)[1]] = v
    return out

def _as_bool(x, default=False):
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        return x.strip().lower() in ("1", "true", "yes", "y", "on")
    if x is None:
        return default
    return bool(x)

def _mae_mse(pred: np.ndarray, true: np.ndarray):
    err = pred - true
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err * err))
    return mae, mse

class FlowerClient(NumPyClient):
    def __init__(
        self,
        net: torch.nn.Module,
        trainloader,
        valloader,
        local_epochs: int,
        lr: float,
        device: torch.device,
        args: SimpleNamespace,
        agg_mode: str,
        local_only: bool = False,
        use_best_for_upload: bool = False,
    ):
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
        self.local_epochs = int(local_epochs)
        self.lr = float(lr)
        self.device = device
        self.args = args
        self.agg_mode = str(agg_mode).lower()
        self.local_only = bool(local_only or self.agg_mode == "local")

        self.server_strategy = getattr(args, "server_strategy", "fedavg")
        self.use_last_step_for_upload = (self.server_strategy == "fedavg") and (not self.local_only)
        self.exp = Exp_Long_Term_Forecast(args)
        self.exp.model = self.net
        self.exp.device = self.device
        self._refresh_param_io()
        self.use_best_for_upload = bool(use_best_for_upload)
        self.use_ema = bool(getattr(args, "use_ema", True))
        self.ema_decay = float(getattr(args, "ema_decay", 0.999))
        self.use_ema_for_upload = bool(getattr(args, "use_ema_for_upload", True))
        self.ema = None
        if self.use_ema:
            self.ema = EMA(
                self.net, decay=self.ema_decay,
                include_keys=("global_ssm","shared_ln")
            )

    def _refresh_param_io(self):
        get_f, set_f = _param_io(self.agg_mode)
        if self.agg_mode == "global" and hasattr(self.net, "get_global_parameters") and hasattr(self.net, "set_global_parameters"):
            get_f = lambda net: net.get_global_parameters()
            set_f = lambda net, ws: net.set_global_parameters(ws)
        self._get_params, self._set_params = get_f, set_f

    def _fmt_float(self, x):
        s = f"{float(x):.6g}"
        return s.replace(".", "p").replace("-", "m")

    def _make_setting(self) -> str:
        a = self.exp.args
        run_tag = getattr(a, "run_tag", None) or os.getenv("RUN_TAG") \
              or socket.gethostname() \
              or datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        parts = [
            getattr(a, "model_id", f"{a.data}_{a.seq_len}_{a.pred_len}"),
            a.model, getattr(a, "dataset_name", a.data),
            f"ft{getattr(a,'features','M')}",
            f"sl{a.seq_len}", f"ll{getattr(a,'label_len',48)}", f"pl{a.pred_len}",
            f"dm{getattr(a,'d_model',0)}",
            f"nh{getattr(a,'n_heads',0)}",
            f"el{getattr(a,'e_layers',0)}",
            f"dl{getattr(a,'d_layers',0)}",
            f"df{getattr(a,'d_ff',0)}",
            f"eb{getattr(a,'embed','timeF')}",
            f"lr{self._fmt_float(getattr(a,'learning_rate',0))}",
            f"bs{getattr(a,'batch_size',0)}",
            f"lamb{self._fmt_float(getattr(a,'lamb',0))}",
            f"un{1 if getattr(a,'use_norm',True) else 0}",
            f"amp{1 if getattr(a,'use_amp',False) else 0}",
            f"tag{run_tag}",
        ]
        return "_".join(str(p) for p in parts if p)[:200]

    def _maybe_update_agg(self, config: Dict[str, Any] | None):
        mode = (config or {}).get("aggregation_mode")
        if mode:
            mode = str(mode).lower()
            if mode != self.agg_mode:
                self.agg_mode = mode
                self._refresh_param_io()
                print(f"[Client] Switch aggregation_mode -> {self.agg_mode} (from server config)")

    def _find_ckpt_path(self, setting: str):
        ckpt_dir = os.path.join(self.exp.args.checkpoints, setting)
        for attr in ("best_model_path", "best_path", "ckpt_path"):
            p = getattr(self.exp, attr, None)
            if p and os.path.isfile(p):
                return p
        for name in ["checkpoint.pth", "checkpoint.pt", "best_model.pth", "checkpoint.pth.tar", "best_model.pth.tar"]:
            p = os.path.join(ckpt_dir, name)
            if os.path.isfile(p):
                return p
        return None

    def _load_best_from_disk(self, setting: str):
        p = self._find_ckpt_path(setting)
        if not p:
            print(f"[Client] WARN: best checkpoint not found under '{self.exp.args.checkpoints}/{setting}'")
            return None
        state = torch.load(p, map_location=self.device)
        if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        self.net.load_state_dict(state, strict=False)
        self.exp.model.load_state_dict(self.net.state_dict(), strict=False)
        return p

    def _eval_mse_mae_by_flag(self, flag: str) -> dict:

        use_ema_now = (self.ema is not None)
        if use_ema_now:
            self.ema.store(self.exp.model)
            self.ema.copy_to(self.exp.model)
        try:
            if flag not in ("val", "test"):
                flag = "val"
            ds, loader = self.exp._get_data(flag=flag)
            try:
                out = self.exp.vali(ds, loader, self.exp._select_criterion())
                if isinstance(out, dict):
                    mse = float(out.get("mse", np.inf))
                    mae = float(out.get("mae", np.inf))
                    if np.isfinite(mse) and np.isfinite(mae):
                        return {"mse": mse, "mae": mae}
            except Exception as e:
                print(f"[WARN] exp.vali() failed ({flag}): {e}")

            if flag == "test" and hasattr(self.exp, "test_metrics"):
                try:
                    tm = self.exp.test_metrics()
                    if isinstance(tm, dict):
                        mse = float(tm.get("mse", np.inf))
                        mae = float(tm.get("mae", np.inf))
                        if np.isfinite(mse):
                            return {"mse": mse, "mae": mae}
                except Exception as e:
                    print(f"[WARN] exp.test_metrics() failed: {e}")
        finally:
            if use_ema_now:
                self.ema.restore(self.exp.model)
        return self._eval_mse_mae_manual(ds, loader)

    def _eval_mse_mae_manual(self, data_set, data_loader) -> dict:
        self.exp.model.eval()
        preds, trues = [], []
        label_len = int(getattr(data_set, "label_len", getattr(self.args, "label_len", 48)))
        pred_len  = int(getattr(data_set, "pred_len",  getattr(self.args, "pred_len", 96)))
        with torch.no_grad():
            for batch in data_loader:
                if isinstance(batch, (list, tuple)) and len(batch) >= 4:
                    batch_x, batch_y, batch_x_mark, batch_y_mark = batch[:4]
                else:
                    batch_x, batch_y = batch[0], batch[1]
                    batch_x_mark = None
                    batch_y_mark = None
                batch_x = batch_x.float().to(self.device, non_blocking=True)
                batch_y = batch_y.float().to(self.device, non_blocking=True)
                if batch_x_mark is not None:
                    batch_x_mark = batch_x_mark.float().to(self.device, non_blocking=True)
                if batch_y_mark is not None:
                    batch_y_mark = batch_y_mark.float().to(self.device, non_blocking=True)
                dec_tail = torch.zeros_like(batch_y[:, -pred_len:, :])
                dec_inp  = torch.cat([batch_y[:, :label_len, :], dec_tail], dim=1).float().to(self.device)
                model_fn = self.exp.model.module if isinstance(self.exp.model, nn.DataParallel) else self.exp.model
                out = model_fn(batch_x, batch_x_mark, dec_inp, batch_y_mark, train=False)
                outputs = out[0] if isinstance(out, (list, tuple)) else out
                f_dim = -1 if getattr(self.args, "features", "M") == "MS" else 0
                outputs = outputs[:, -pred_len:, f_dim:]
                batch_y = batch_y[:, -pred_len:, f_dim:]
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if getattr(data_set, "scale", False) and getattr(self.args, "inverse", False):
                    shape = outputs.shape
                    outputs = data_set.inverse_transform(outputs.reshape(-1, outputs.shape[-1])).reshape(shape)
                    batch_y = data_set.inverse_transform(batch_y.reshape(-1, batch_y.shape[-1])).reshape(shape)
                if outputs.shape == batch_y.shape:
                    preds.append(outputs)
                    trues.append(batch_y)
                else:
                    print(f"[WARN] skip a batch due to shape mismatch: {outputs.shape} vs {batch_y.shape}")
        if len(preds) == 0:
            print("[WARN] no batch aggregated; return +inf metrics to avoid crash")
            return {"mse": float("inf"), "mae": float("inf")}
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        mae, mse = _mae_mse(preds, trues)
        return {"mse": mse, "mae": mae}

    def get_parameters(self, config):
        self._maybe_update_agg(config)
        return self._get_params(self.net)

    def fit(self, parameters, config):
        self._maybe_update_agg(config)
        if (not self.local_only) and (parameters is not None):
            try:
                self._set_params(self.net, parameters)
            except Exception as e:
                print("[WARN] Skip loading server params due to shape mismatch:", e)
        self.exp.model.load_state_dict(self.net.state_dict(), strict=False)

        setting = self._make_setting()
        self.exp.args.train_epochs = self.local_epochs

        if self.ema is not None:
            def _ema_hook():
                self.ema.update(self.exp.model)
            setattr(self.exp, "on_after_optimizer_step", _ema_hook)
        _ = self.exp.train(setting)

        n_train = len(self.trainloader.dataset)
        _, test_loader = self.exp._get_data(flag="test")
        n_test = len(test_loader.dataset) if getattr(test_loader, "dataset", None) is not None else 0

        best_p = None
        if getattr(self, "use_last_step_for_upload", False):
            self.net.load_state_dict(self.exp.model.state_dict(), strict=False)
            post_test = self._eval_mse_mae_by_flag("test")
            metrics = {
                "mse": post_test["mse"],
                "mae": post_test["mae"],
                "data": getattr(self.args, "dataset_name", self.args.data),
                "phase": "post_fit_test",
                "n_train": int(n_train),
                "n_test": int(n_test),
            }
        else:
            best_p = self._load_best_from_disk(setting)
            if best_p:
                print(f"[Client] Loaded best checkpoint for evaluate(): {best_p}")
            else:
                self.net.load_state_dict(self.exp.model.state_dict(), strict=False)
            val_mm = self._eval_mse_mae_by_flag("val")
            metrics = {
                "mse": val_mm["mse"],
                "mae": val_mm["mae"],
                "data": getattr(self.args, "dataset_name", self.args.data),
                "phase": "fit_local_best_val",
                "n_train": int(n_train),
                "n_test": int(n_test),
            }

        new_params = self._get_params(self.net)
        num_examples = n_train
        self._last_setting = setting
        self._last_ckpt = best_p
        return new_params, num_examples, metrics

    def evaluate(self, parameters, config):
        self._maybe_update_agg(config)
        setting = getattr(self, "_last_setting", self._make_setting())

        if self.local_only:
            loaded = self._load_best_from_disk(setting)
            if not loaded:
                print("[Client] Local-only: best ckpt not found, evaluating in-memory weights.")
        else:
            if parameters is not None:
                try:
                    self._set_params(self.net, parameters)
                except Exception as e:
                    print("[WARN] Skip loading server params due to shape mismatch:", e)
            self.exp.model.load_state_dict(self.net.state_dict(), strict=False)

        def _sig_of(lst):
            if not lst:
                return float("nan")
            return float(np.mean([np.linalg.norm(a) for a in lst]))
        sig = _sig_of(self._get_params(self.net))
        prev = getattr(self, "_last_eval_sig", float("nan"))
        print(f"[检查Client {self.args.partition_id}] eval-param-signature mean_norm={sig:.6f}, delta={sig-(prev if math.isfinite(prev) else 0):+.6f}")
        self._last_eval_sig = sig

        test_dataset, test_loader = self.exp._get_data(flag="test")
        if getattr(test_loader, "dataset", None) is None or len(test_loader.dataset) == 0:
            print("[WARN] no batch aggregated; return +inf metrics to avoid crash")
            return float("inf"), 0, {
                "mse": float("inf"),
                "mae": float("inf"),
                "data": getattr(self.args, "dataset_name", self.args.data),
                "phase": "test_global" if not self.local_only else "test_best",
            }

        test_mm = self._eval_mse_mae_by_flag("test")
        loss = float(test_mm["mse"])
        n_examples = len(test_loader.dataset)
        metrics = {
            "mse": test_mm["mse"],
            "mae": test_mm["mae"],
            "data": getattr(self.args, "dataset_name", self.args.data),
            "phase": "test_global" if not self.local_only else "test_best",
        }
        return loss, n_examples, metrics

def client_fn(context: Context):
    raw = dict(context.run_config)
    rc: Dict[str, Any] = {}
    for k, v in raw.items():
        if k.startswith("run_config."):
            rc[k[len("run_config."):]] = v
        else:
            rc[k] = v
    data_list       = _read_map("data_list", rc)
    root_path_list  = _read_map("root_path_list", rc)
    data_path_list  = _read_map("data_path_list", rc)
    freq_list       = _read_map("freq_list", rc)
    bs_list         = _read_map("batch_size_list", rc)
    seq_len_list    = _read_map("seq_len_list", rc)
    label_len_list  = _read_map("label_len_list", rc)
    pred_len_list   = _read_map("pred_len_list", rc)
    features_list   = _read_map("features_list", rc)
    target_list     = _read_map("target_list", rc)
    enc_in_list   = _read_map("enc_in_list", rc)
    dec_in_list   = _read_map("dec_in_list", rc)
    c_out_list    = _read_map("c_out_list", rc)
    d_model_list  = _read_map("d_model_list", rc)
    d_ff_list     = _read_map("d_ff_list", rc)
    d_state_list  = _read_map("d_state_list", rc)
    e_layers_list = _read_map("e_layers_list", rc)
    lr_list       = _read_map("learning_rate_list", rc)
    lamb_list     = _read_map("lamb_list", rc)
    lambda_g_low_list = _read_map("lambda_g_low_list", rc)
    lambda_l_hi_list  = _read_map("lambda_l_hi_list", rc)
    gate_init_bias_list = _read_map("gate_init_bias_list", rc)
    local_patch_len_list = _read_map("local_patch_len_list", rc)
    use_best_for_upload = bool(rc.get("use_best_for_upload", False))
    partition_id = context.node_config.get("partition-id", 0)
    num_partitions = int(rc.get("num-partitions", rc.get("num_partitions", 1)))
    use_multi = _as_bool(rc.get("use_multi_dataset", False))
    agg_mode = str(rc.get("aggregation_mode", "full")).lower()
    assert agg_mode in ("full", "global", "local", "global_ln", "global_all"), f"Invalid aggregation_mode: {agg_mode}"
    model_name = str(rc.get("model", "ResMambaTP"))
    server_strategy = str(rc.get("server_strategy", "fedavg")).lower()
    local_only = (server_strategy == "local") or (agg_mode == "local")
    batch_size = int(rc.get("batch-size", rc.get("batch_size", 32)))
    local_epochs = int(rc.get("local-epochs", rc.get("local_epochs", 10)))
    lr = float(rc.get("learning-rate", rc.get("learning_rate", 1e-4)))
    seq_len = int(rc.get("seq-len", rc.get("seq_len", 96)))
    label_len = int(rc.get("label-len", rc.get("label_len", 48)))
    pred_len = int(rc.get("pred-len", rc.get("pred_len", 96)))
    d_model = int(rc.get("d-model", rc.get("d_model", 512)))
    d_state = int(rc.get("d-state", rc.get("d_state", 32)))
    d_ff = int(rc.get("d-ff", rc.get("d_ff", 2048)))
    n_heads = int(rc.get("n-heads", rc.get("n_heads", 8)))
    e_layers = int(rc.get("e-layers", rc.get("e_layers", 2)))
    dropout = float(rc.get("dropout", 0.1))
    output_attention = bool(rc.get("output-attention", rc.get("output_attention", False)))
    use_norm = bool(rc.get("use-norm", rc.get("use_norm", True)))
    embed = str(rc.get("embed", "timeF"))
    activation = str(rc.get("activation", "gelu"))
    class_strategy = str(rc.get("class-strategy", rc.get("class_strategy", "projection")))
    head_type = str(rc.get("head-type", rc.get("head_type", "forecast")))
    patience = int(rc.get("patience", rc.get("patience", rc.get("patience", 3))))
    data = str(rc.get("data", "ETTh1"))
    root_path = str(rc.get("root_path", "./TSMambaFL/dataset/ETT-small"))
    data_path = str(rc.get("data_path", f"{data}.csv"))
    freq = str(rc.get("freq", "h"))
    features = str(rc.get("features", "M"))
    target = str(rc.get("target", "OT"))
    scale = _as_bool(rc.get("scale", False))
    inverse = _as_bool(rc.get("inverse", scale))
    enc_in = int(rc.get("enc_in", 7))
    dec_in = int(rc.get("dec_in", enc_in))
    c_out  = int(rc.get("c_out",  enc_in))

    if use_multi:
        key = str(partition_id)
        if key not in data_list:
            raise ValueError(f"No entry for client {partition_id} in data_list; check your TOML config.")
        data      = data_list[key]
        root_path = root_path_list.get(key, root_path)
        data_path = data_path_list.get(key, data_path)
        freq      = str(freq_list.get(key, freq))

        bs         = int(bs_list.get(key, batch_size))
        seq_k      = int(seq_len_list.get(key, seq_len))
        label_k    = int(label_len_list.get(key, label_len))
        pred_k     = int(pred_len_list.get(key, pred_len))
        features_k = str(features_list.get(key, features))
        target_k   = str(target_list.get(key, target))

        enc_in_k   = int(enc_in_list.get(key, rc.get("enc_in", 0) or 0))
        dec_in_k   = int(dec_in_list.get(key, rc.get("dec_in", 0) or 0))
        c_out_k    = int(c_out_list.get(key,  rc.get("c_out", 0) or 0))

        d_model_k  = int(d_model_list.get(key,  d_model))
        d_state_k  = int(d_state_list.get(key,  d_state))
        d_ff_k     = int(d_ff_list.get(key,     d_ff))
        e_layers_k = int(e_layers_list.get(key, e_layers))

        lr_k       = float(lr_list.get(key,   lr))
        lamb_k     = float(lamb_list.get(key, rc.get("lamb", 0.0)))

        d_model, d_state, d_ff, e_layers = d_model_k, d_state_k, d_ff_k, e_layers_k
        lr, lamb = lr_k, lamb_k

        enc_in = enc_in_k if enc_in_k > 0 else None
        dec_in = dec_in_k if dec_in_k > 0 else enc_in
        c_out  = c_out_k  if c_out_k  > 0 else enc_in

        dataset_name = _pretty_dataset_name(data, data_path, freq)
        print(f"*** MULTI branch for client {partition_id} ***")
        print(f"  ▶ dataset: {dataset_name}")
        print(f"  ▶ freq     = {freq}  (from freq_list or global default)")
        print(f"  ▶ bs= {bs}")
        print(f"  ▶ L/La/H   = {seq_k}/{label_k}/{pred_k}")
        print(f"  ▶ features = {features_k}, target = {target_k}")
        
        trainloader, valloader = load_data(
            partition_id=0, num_partitions=1,
            batch_size=bs, seq_len=seq_k, pred_len=pred_k, label_len=label_k,
            data=data, root_path=root_path, data_path=data_path, freq=freq,
            features=features_k, target=target_k, scale=scale,
        )
        batch_size, seq_len, label_len, pred_len, features, target = bs, seq_k, label_k, pred_k, features_k, target_k
    else:
        dataset_name = _pretty_dataset_name(data, data_path, freq)
        print(f"*** SINGLE branch for client {partition_id} ***")
        print(f"  ▶ data     = {data}")
        print(f"  ▶ root_path= {root_path}")
        print(f"  ▶ data_path= {data_path}")
        print(f"  ▶ freq     = {freq}")
        print(f"  ▶ dataset display name: {dataset_name}")

        trainloader, valloader = load_data(
            partition_id=partition_id, num_partitions=num_partitions,
            batch_size=batch_size, seq_len=seq_len, pred_len=pred_len, label_len=label_len,
            data=data, root_path=root_path, data_path=data_path, freq=freq,
            features=features, target=target, scale=scale,
        )

    print(f"[Client {partition_id}] dataset tag = {dataset_name} (data={data}, file={data_path}, freq={freq})")
    print("-----------------------------------------------------")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(
            f"[Client {partition_id}] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}, "
            f"torch.cuda.device_count()={torch.cuda.device_count()}"
        )

    NetClass = None
    for mod_path in (f"TSMambaFL.models.{model_name}", f"TSMambaFL.model.{model_name}"):
        try:
            module = importlib.import_module(mod_path)
            if hasattr(module, model_name):
                NetClass = getattr(module, model_name)
                break
            if hasattr(module, "Model"):
                NetClass = getattr(module, "Model")
                break
        except Exception:
            continue
    if NetClass is None:
        raise ImportError(f"Cannot import model class for '{model_name}' from TSMambaFL.models or .model")

    gate_bias_global = float(rc.get("gate_init_bias", -2.0))
    key = str(partition_id)
    if key in gate_init_bias_list:
        try:
            gate_bias_global = float(gate_init_bias_list[key])
        except Exception:
            pass
    lambda_g_low_val = float(rc.get("lambda_g_low", 0.5))
    lambda_l_hi_val  = float(rc.get("lambda_l_hi", 1.0))
    local_patch_len_val = int(rc.get("local_patch_len", 8))
    if key in lambda_g_low_list:
        try:
            lambda_g_low_val = float(lambda_g_low_list[key])
        except Exception:
            pass
    if key in lambda_l_hi_list:
        try:
            lambda_l_hi_val = float(lambda_l_hi_list[key])
        except Exception:
            pass
    if key in local_patch_len_list:
        try:
            local_patch_len_val = int(local_patch_len_list[key])
        except Exception:
            pass

    configs = SimpleNamespace(
        seq_len=seq_len, label_len=label_len, pred_len=pred_len,
        d_model=d_model, d_state=d_state, d_ff=d_ff,
        n_heads=n_heads, e_layers=e_layers, dropout=dropout,
        embed=embed, activation=activation,
        output_attention=output_attention, use_norm=use_norm,
        freq=freq, class_strategy=class_strategy,
        head_type=head_type, use_gpu=torch.cuda.is_available(),
        model=model_name,
        d_conv=int(rc.get("d_conv", 4)), expand=int(rc.get("expand", 2)),
        local_mode=str(rc.get("local_mode", "none")).lower(),
        local_input=str(rc.get("local_input", "residual")).lower(),
        detach_residual=bool(rc.get("detach_residual", True)),
        point_hidden=int(rc.get("point_hidden", 16)),
        local_hidden=int(rc.get("local_hidden", 128)),
        local_dropout=float(rc.get("local_dropout", 0.1)),
        local_d_model=int(rc.get("local_d_model", 64)),
        local_n_heads=int(rc.get("local_n_heads", 4)),
        local_n_layers=int(rc.get("local_n_layers", 1)),
        local_d_ff=int(rc.get("local_d_ff", 128)),
        adapter_type=str(rc.get("adapter_type", "affine")),
        adapter_rank=int(rc.get("adapter_rank", 4)),
        adapter_dropout=float(rc.get("adapter_dropout", 0.0)),
        local_d_state=int(rc.get("local_d_state", 8)),
        local_d_conv=int(rc.get("local_d_conv", 2)),
        local_expand=int(rc.get("local_expand", 2)),
        spec_aux_weight=float(rc.get("spec_aux_weight", 0.2)),
        periodic_snap_list=[],
        gate_init_bias=gate_bias_global,
        patch_d=int(rc.get("patch_d", 4)),
        periodic_mode=str(rc.get("periodic_mode", "fft")),
        periodic_topk=int(rc.get("periodic_topk", 2)),
        periodic_ema=float(rc.get("periodic_ema", 0.85)),
        periodic_score_thresh=float(rc.get("periodic_score_thresh", 0.0)),
        periodic_use_hann=bool(rc.get("periodic_use_hann", True)),
        periodic_alpha_init=float(rc.get("periodic_alpha_init", 0.0)),
        periodic_neighbor_width=int(rc.get("periodic_neighbor_width", 1)),
        periodic_max_beta=float(rc.get("periodic_max_beta", 3.0)),
        residual_base=str(rc.get("residual_base", "enh")),
        enc_in=enc_in or 0,
        dec_in=dec_in or enc_in or 0,
        c_out=c_out or enc_in or 0,
        use_channel_pe=bool(rc.get("use_channel_pe", True)),
        local_patch_len=local_patch_len_val,
        local_patch_stride=int(rc.get("local_patch_stride", 0)),
        return_aux=bool(rc.get("return_aux", True)),
    )

    net = NetClass(configs).to(device)
    warmup_lazy_modules(net, trainloader, device)
    resolved_run_tag = str(rc.get("run_tag", "")).strip() or os.getenv("RUN_TAG") or socket.gethostname()
    print(f"[Client {partition_id}] USING run_tag = {resolved_run_tag}")

    args = SimpleNamespace(
        partition_id=partition_id, num_partitions=num_partitions,
        freq=freq, data=data, root_path=root_path, data_path=data_path,
        seq_len=seq_len, label_len=label_len, pred_len=pred_len,
        features=features, target=target,
        batch_size=batch_size, num_workers=int(rc.get("num-workers", 4)),
        learning_rate=lr, train_epochs=local_epochs,
        patience=patience, lamb=float(lamb),
        checkpoints=str(rc.get("checkpoints", "./checkpoints")),
        use_amp=bool(rc.get("use-amp", False)),
        output_attention=output_attention,
        use_multi_gpu=False, use_gpu=torch.cuda.is_available(),
        device_ids=[0], inverse=bool(rc.get("inverse", False)),
        model=configs.model, gpu=0,
        use_norm=use_norm, d_model=d_model, d_state=d_state,
        d_ff=d_ff, embed=embed, dropout=dropout,
        class_strategy=class_strategy, e_layers=e_layers,
        activation=activation, head_type=head_type,
        lradj=str(rc.get("lradj", "type1")),
        two_stage=bool(rc.get("two-stage", rc.get("two_stage", False))),
        stage1_epochs=int(rc.get("stage1-epochs", rc.get("stage1_epochs", max(1, int(local_epochs) - 1)))),
        stage2_epochs=int(rc.get("stage2-epochs", rc.get("stage2_epochs", 1))),
        run_seed=int(rc.get("run_seed", 1)),
        local_tf_axis=rc.get("time"),
        scale=scale,
        dataset_name=_pretty_dataset_name(data, data_path, freq),
        lambda_back=float(rc.get("lambda_back", 1e-3)),
        local_dropout=float(rc.get("local_dropout", 0.1)),
        server_strategy=server_strategy,
        run_tag=resolved_run_tag,
        bandloss_enabled=bool(rc.get("bandloss_enabled", True)),
        band_mode=str(rc.get("band_mode", "adaptive")),
        band_frac=float(rc.get("band_frac", 0.15)),
        band_widen=float(rc.get("band_widen", 1.2)),
        band_conf_thr=float(rc.get("band_conf_thr", 5.0)),
        lambda_g_low=lambda_g_low_val,
        lambda_l_hi=lambda_l_hi_val,
        use_patch_struct=bool(rc.get("use_patch_struct", False)),
        ps_delta=int(rc.get("ps_delta", 48)),
        lambda_g_low_list=lambda_g_low_list,
        lambda_l_hi_list=lambda_l_hi_list,
        gate_init_bias_list=gate_init_bias_list,
        use_ema=bool(rc.get("use_ema", True)),
        ema_decay=float(rc.get("ema_decay", 0.999)),
        use_ema_for_upload=bool(rc.get("use_ema_for_upload", True)),
    )

    client = FlowerClient(
        net, trainloader, valloader, local_epochs, lr, device, args,
        agg_mode=agg_mode, local_only=local_only,
        use_best_for_upload=use_best_for_upload,
    )
    client.exp.model = client.net
    client.exp.device = device
    return client.to_client()

def _pretty_dataset_name(data: str, data_path: str, freq: str) -> str:
    if data != "custom":
        return data
    base = os.path.splitext(os.path.basename(data_path or ""))[0].lower()
    mapping = {
        "national_illness": "illness",
        "exchange_rate":    "exchange",
        "weather":          "weather",
        "electricity":      "electricity",
    }
    return mapping.get(base, f"custom:{base or 'unknown'}")

app = ClientApp(client_fn)
