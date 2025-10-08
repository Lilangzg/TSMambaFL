# TSMambaFL/server_app.py
from typing import List, Tuple, Dict, Optional, Any
import math
from flwr.common import (
    Context, Metrics, EvaluateRes, FitRes,
    ndarrays_to_parameters, Parameters,parameters_to_ndarrays,
)
from types import SimpleNamespace
import importlib
import torch
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg, FedAdam
from flwr.server.client_manager import ClientManager
from TSMambaFL.task import (
    load_data,
    warmup_lazy_modules,
    get_weights, set_weights,
    get_global_weights, set_global_weights,
    get_global_all_weights,set_global_all_weights,
    get_global_ln_weights,set_global_ln_weights
)

def micro_average(pairs: List[Tuple[int, float]]) -> float:
    total = sum(n for n, _ in pairs) or 1
    s = sum(n * float(v) for n, v in pairs)
    return s / total

def macro_mean(values: List[float]) -> float:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return float("nan")
    return sum(vals) / len(vals)

def macro_average_metrics(metric_pairs: List[Tuple[int, Metrics]]) -> Metrics:
    sum_map: Dict[str, float] = {}
    cnt_map: Dict[str, int] = {}
    for _, m in metric_pairs:
        for k, v in (m or {}).items():
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                sum_map[k] = sum_map.get(k, 0.0) + float(v)
                cnt_map[k] = cnt_map.get(k, 0) + 1
    return {k: sum_map[k] / cnt_map[k] for k in sum_map.keys() if cnt_map[k] > 0}

def _ndarrays_signature(params: Parameters) -> Tuple[int, Tuple[Tuple[int, ...], ...]]:
    arrs = parameters_to_ndarrays(params)
    shapes = tuple(tuple(a.shape) for a in arrs)
    return len(arrs), shapes

def _filter_inconsistent_results(results: List[Tuple[object, FitRes]]) -> List[Tuple[object, FitRes]]:
    if not results:
        return results
    try:
        exp_n, exp_shapes = _ndarrays_signature(results[0][1].parameters)
    except Exception:
        return results

    kept, dropped = [], []
    for cp, fr in results:
        try:
            n, shapes = _ndarrays_signature(fr.parameters)
        except Exception as e:
            dropped.append((getattr(cp, "cid", repr(cp)), f"decode-failed: {e}"))
            continue
        if n != exp_n or shapes != exp_shapes:
            dropped.append((getattr(cp, "cid", repr(cp)), f"n={n} vs {exp_n}, shapes-mismatch"))
        else:
            kept.append((cp, fr))

    if dropped:
        print("[WARN] The following clients were dropped from aggregation due to parameter shape mismatch:")
        for cid, why in dropped:
            print(f"       - client {cid}: {why}")
    return kept if kept else results

class FedAvgBest(FedAvg):
    def __init__(
        self,
        *args,
        total_rounds: Optional[int] = None,
        select_key: str = "mse",  # 'mse' 或 'loss'
        select_from: str = "evaluate",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.best_round = 0
        self.best_value = float("inf")
        self.total_rounds = total_rounds
        self.select_key = select_key
        self._last_agg_metrics: Metrics = {}
        self.best_parameters: Optional[Parameters] = None
        self.select_from = str(select_from).lower()

    def aggregate_fit(self, rnd: int, results: List[Tuple[object, FitRes]], failures):
        if results:
            print(f"\n [Round {rnd}] Client fit metrics (post-fit on clients):")
            for client_proxy, fit_res in results:
                cid = getattr(client_proxy, "cid", repr(client_proxy))
                n_train = fit_res.num_examples
                m = fit_res.metrics or {}
                mse = m.get("mse"); mae = m.get("mae"); data = m.get("data", "unknown")
                n_test = m.get("n_test", None)
                phase  = m.get("phase", "fit_local")
                ex_str = f"train={int(n_train):5d}"
                if n_test is not None:
                    try:
                        ex_str += f", test={int(n_test):5d}"
                    except Exception:
                        pass
                print(
                    f"  • client {cid:<3} ({data:12s}): {ex_str}, "
                    f"mse={float(mse) if mse is not None else float('nan'):.4f}, "
                    f"mae={float(mae) if mae is not None else float('nan'):.4f}, "
                    f"phase={phase}"
                )
        parameters_aggregated, aggregated_metrics = super().aggregate_fit(rnd, results, failures)
        self._last_agg_metrics = aggregated_metrics or {}
        print(f"[Round {rnd}] Aggregated fit metrics (client post-fit test) → {self._last_agg_metrics}")
        if self.select_from == "fit":
            select_now = float(self._last_agg_metrics.get(self.select_key, float("inf")))
            if select_now < self.best_value - 1e-12:
                self.best_value = select_now
                self.best_round = rnd
                self.best_parameters = parameters_aggregated
                print(f"\n New best at round {rnd} (fit macro {self.select_key}={select_now:.6f})")
            if self.total_rounds and rnd >= self.total_rounds:
                print(f" Training finished. Best round = {self.best_round} "
                      f"(fit macro {self.select_key} = {self.best_value:.6f})")
        return parameters_aggregated, self._last_agg_metrics
    
    def aggregate_evaluate(self, rnd: int, results: List[Tuple[object, EvaluateRes]], failures):
        print(f"\n [Round {rnd}] Individual client eval metrics:")
        loss_pairs: List[Tuple[int, float]] = []
        mse_list: List[float] = []
        mae_list: List[float] = []
        metric_pairs: List[Tuple[int, Metrics]] = []

        for client_proxy, eval_res in results:
            cid = getattr(client_proxy, "cid", repr(client_proxy))
            n = int(eval_res.num_examples)
            loss = float(eval_res.loss if eval_res.loss is not None else math.inf)
            m = eval_res.metrics or {}
            mse = float(m.get("mse", loss))
            mae = float(m.get("mae", math.inf))
            dataset = m.get("data", "unknown")
            print(f" client {cid:<3} ({dataset:12s}): examples={n:5d}, mse={mse:.4f}, mae={mae:.4f}")
            loss_pairs.append((n, mse))
            mse_list.append(mse)
            mae_list.append(mae)
            metric_pairs.append((n, {"mse": mse, "mae": mae}))

        micro_mse = micro_average(loss_pairs) 
        macro_mse = macro_mean(mse_list)  
        macro_mae = macro_mean(mae_list)
        
        _ = super().aggregate_evaluate(rnd, results, failures)
        
        print(f"[Round {rnd}] Aggregated eval (micro)  mse → {micro_mse:.6f}")
        print(f"[Round {rnd}] Aggregated eval (macro)  mse → {macro_mse:.6f}, mae → {macro_mae:.6f}\n")
        aggregated_metrics = {"mse": macro_mse, "mae": macro_mae}
        
        if self.select_from == "evaluate":
            select_now = macro_mse if self.select_key in ("mse", "loss") else macro_mae
            if select_now < self.best_value - 1e-12:
                self.best_value = select_now
                self.best_round = rnd
                print(f"\n New best at round {rnd} (eval macro {self.select_key}={select_now:.6f})")

            if self.total_rounds and rnd >= self.total_rounds:
                print(f"Training finished. Best round = {self.best_round} "
                      f"(eval macro {self.select_key} = {self.best_value:.6f})")
        return micro_mse, aggregated_metrics

class FedAvgNoEval(FedAvgBest):
    def configure_evaluate(self, rnd: int, parameters, client_manager: ClientManager):
        return [] 

    def aggregate_evaluate(self, rnd, results, failures):
        print(f"[Round {rnd}] Server-side evaluate disabled for FedAvg.")
        return 0.0, {}
    
class FedAdamBest(FedAdam):
    def __init__(
        self,
        *args,
        total_rounds: Optional[int] = None,
        select_key: str = "mse",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.best_round = 0
        self.best_value = float("inf")
        self.total_rounds = total_rounds
        self.select_key = select_key
        self._last_agg_metrics: Metrics = {}

    def aggregate_fit(self, rnd, results, failures):
        if results:
            print(f"\n [Round {rnd}] Client fit metrics:")
            for client_proxy, fit_res in results:
                cid = getattr(client_proxy, "cid", repr(client_proxy))
                n = fit_res.num_examples
                m = fit_res.metrics or {}
                mse = m.get("mse"); mae = m.get("mae"); data = m.get("data", "unknown")
                print(
                    f"  • client {cid:<3} ({data:12s}): "
                    f"examples={n:5d}, mse={float(mse) if mse is not None else float('nan'):.4f}, "
                    f"mae={float(mae) if mae is not None else float('nan'):.4f}"
                )
        
        results = _filter_inconsistent_results(results)

        parameters_aggregated, aggregated_metrics = super().aggregate_fit(rnd, results, failures)
        self._last_agg_metrics = aggregated_metrics or {}
        print(f"[Round {rnd}] Aggregated fit metrics → {self._last_agg_metrics}")
        return parameters_aggregated, self._last_agg_metrics

    def aggregate_evaluate(self, rnd, results, failures):
        print(f"\n [Round {rnd}] Individual client eval metrics:")
        loss_pairs, mse_list, mae_list, metric_pairs = [], [], [], []
        for client_proxy, eval_res in results:
            cid = getattr(client_proxy, "cid", repr(client_proxy))
            n = int(eval_res.num_examples)
            loss = float(eval_res.loss if eval_res.loss is not None else math.inf)  # = mse
            m = eval_res.metrics or {}
            mse = float(m.get("mse", loss)); mae = float(m.get("mae", math.inf))
            data = m.get("data", "unknown")
            print(f"  • client {cid:<3} ({data:12s}): examples={n:5d}, mse={mse:.4f}, mae={mae:.4f}")
            loss_pairs.append((n, mse)); mse_list.append(mse); mae_list.append(mae); metric_pairs.append((n, {"mse": mse, "mae": mae}))

        micro_mse = micro_average(loss_pairs)
        macro_mse = macro_mean(mse_list)
        macro_mae = macro_mean(mae_list)

        _ = super().aggregate_evaluate(rnd, results, failures)

        select_now = macro_mse if self.select_key in ("mse", "loss") else macro_mse
        if select_now < self.best_value - 1e-12:
            self.best_value = select_now
            self.best_round = rnd
            print(f"\n New best at round {rnd} (macro {self.select_key}={select_now:.6f})")

        print(f" [Round {rnd}] Aggregated eval (micro)  mse → {micro_mse:.6f}")
        print(f" [Round {rnd}] Aggregated eval (macro)  mse → {macro_mse:.6f}, mae → {macro_mae:.6f}\n")

        return micro_mse, {"mse": macro_mse, "mae": macro_mae}

class NoAggregation(FedAvgBest):
    def aggregate_fit(self, rnd, results, failures):
        if results:
            print(f"\n  [Round {rnd}] Client fit metrics:")
            for client_proxy, fit_res in results:
                cid = getattr(client_proxy, "cid", repr(client_proxy))
                n = fit_res.num_examples
                m = fit_res.metrics or {}
                mse = m.get("mse"); mae = m.get("mae"); data = m.get("data", "unknown")
                print(
                    f"  • client {cid:<3} ({data:12s}): "
                    f"examples={n:5d}, mse={float(mse) if mse is not None else float('nan'):.4f}, "
                    f"mae={float(mae) if mae is not None else float('nan'):.4f}"
                )
        metric_pairs = [(fit_res.num_examples, {"mse": (fit_res.metrics or {}).get("mse"),
                                                "mae": (fit_res.metrics or {}).get("mae")})
                        for _, fit_res in results]
        aggregated_metrics = macro_average_metrics(metric_pairs)
        print(" Local-only: skip weight aggregation (no FedAvg/FedAdam).")
        return None, aggregated_metrics

    def aggregate_evaluate(self, rnd, results, failures):
        print(f"\n [Round {rnd}] Individual client eval metrics:")
        loss_pairs, mse_list, mae_list, metrics_pairs = [], [], [], []
        for client_proxy, eval_res in results:
            cid = getattr(client_proxy, "cid", repr(client_proxy))
            n = int(eval_res.num_examples)
            loss = float(eval_res.loss) if eval_res.loss is not None else float("inf")
            m = eval_res.metrics or {}
            mse = float(m.get("mse", loss)); mae = float(m.get("mae", float("inf")))
            data = m.get("data", "unknown")
            print(f"  • client {cid:<3} ({data:12s}): examples={n:5d}, mse={mse:.4f}, mae={mae:.4f}")
            loss_pairs.append((n, mse)); mse_list.append(mse); mae_list.append(mae)
            metrics_pairs.append((n, {"mse": mse, "mae": mae}))

        micro_mse = micro_average(loss_pairs)
        macro_mse = macro_mean(mse_list)
        macro_mae = macro_mean(mae_list)

        print(f" [Round {rnd}] Aggregated eval (micro)  mse → {micro_mse:.6f}")
        print(f" [Round {rnd}] Aggregated eval (macro)  mse → {macro_mse:.6f}, mae → {macro_mae:.6f}\n")

        if self.total_rounds and rnd >= self.total_rounds:
            if math.isfinite(macro_mse):
                print(f" Training finished.  Best round = {self.best_round} (macro mse = {self.best_value:.6f})")
            else:
                print(" Training finished. No valid eval results to select best round.")

        return micro_mse, {"mse": macro_mse, "mae": macro_mae}


def _make_initial_parameters(rc: Dict[str, Any]) -> Parameters:
    def rcget(rc_map, key, default=None):
        return rc_map.get(key, rc_map.get(f"run_config.{key}", default))

    model_name = rcget(rc, "model", "ResM")
    seq_len = int(rcget(rc, "seq_len", 96))
    pred_len = int(rcget(rc, "pred_len", 96))
    d_model = int(rcget(rc, "d_model", 128))
    d_state = int(rcget(rc, "d_state", 16))
    d_conv  = int(rcget(rc, "d_conv", 4))
    expand  = int(rcget(rc, "expand", 2))
    dropout = float(rcget(rc, "dropout", 0.0))
    use_norm = bool(rcget(rc, "use_norm", True))

    configs = SimpleNamespace(
        seq_len=seq_len, pred_len=pred_len,
        d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand,
        dropout=dropout, use_norm=use_norm,
        local_input="residual", detach_residual=True,
        local_d_model=64, local_d_state=8, local_d_conv=2, local_expand=2, local_dropout=0.1,
        model=model_name,
        periodic_mode="off",
    )

    module = importlib.import_module(f"TSMambaFL.model.{model_name}")
    NetClass = getattr(module, "Model") if hasattr(module, "Model") else getattr(module, model_name)
    net = NetClass(configs).to("cpu").eval()

    agg_mode = str(rcget(rc, "aggregation_mode", "full")).lower()

    if agg_mode in ("global_all", "all"):
        arrs = get_global_all_weights(net)
    elif agg_mode in ("global_ln", "globalln"):
        arrs = get_global_ln_weights(net)
    elif agg_mode in ("global", "global_ssm"):
        arrs = get_global_weights(net)
    elif agg_mode in ("full", "model"):
        arrs = get_weights(net)
    elif agg_mode in ("local",):
        arrs = []
    else:
        print(f"[WARN] Unknown aggregation_mode={agg_mode}, fallback to full-model weights.")
        arrs = get_weights(net)

    return ndarrays_to_parameters(arrs) if arrs else None


def server_fn(context: Context) -> ServerAppComponents:
    rc = context.run_config

    def rcget(rc_map, key, default=None):
        return rc_map.get(key, rc_map.get(f"run_config.{key}", default))

    num_rounds = int(rcget(rc, "num-server-rounds", rcget(rc, "num_server_rounds", 10)))
    fraction_fit = float(rcget(rc, "fraction-fit", rcget(rc, "fraction_fit", 1.0)))
    fraction_evaluate = float(rcget(rc, "fraction-evaluate", rcget(rc, "fraction_evaluate", 1.0)))
    min_fit_clients = int(rcget(rc, "min-fit-clients", rcget(rc, "min_fit_clients", 1)))
    min_evaluate_clients = int(rcget(rc, "min-evaluate-clients", rcget(rc, "min_evaluate_clients", 1)))
    min_available_clients = int(rcget(rc, "min-available-clients", rcget(rc, "min_available_clients", 1)))
    select_key = str(rcget(rc, "select_key", "mse")).lower() 
    aggregation_mode = str(rcget(rc, "aggregation_mode", "full")).lower()
    server_strategy = str(rcget(rc, "server_strategy", "fedavg")).lower() 

    print("\n========== Server Config ==========")
    print(f"Aggregation mode      : {aggregation_mode}")
    print(f"Strategy              : {server_strategy}")
    print(f"Rounds                : {num_rounds}")
    print(f"fraction_fit          : {fraction_fit}")
    print(f"fraction_evaluate     : {fraction_evaluate}")
    print(f"min_fit_clients       : {min_fit_clients}")
    print(f"min_evaluate_clients  : {min_evaluate_clients}")
    print(f"min_available_clients : {min_available_clients}")
    print(f"best-round select_key: {select_key}  (macro {select_key})")
    print("===================================\n")

    num_parts = int(rcget(rc, "num-partitions", rcget(rc, "num_partitions", 0)))
    dataset_map = {}
    for i in range(num_parts):
        name = rc.get(f"data_list.{i}") or rc.get(f"run_config.data_list.{i}")
        if name is not None:
            dataset_map[i] = name
    if dataset_map:
        print("Client → Dataset map:")
        for k, v in dataset_map.items():
            print(f"  client {k}: {v}")

    if server_strategy == "local":
        strategy = NoAggregation(
            fraction_fit=fraction_fit,
            fraction_evaluate=fraction_evaluate,
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            fit_metrics_aggregation_fn=macro_average_metrics,    
            evaluate_metrics_aggregation_fn=macro_average_metrics, 
            total_rounds=num_rounds,
            select_key=select_key,
        )
        strategy.client_dataset_map = dataset_map
        config = ServerConfig(num_rounds=num_rounds)
        return ServerAppComponents(strategy=strategy, config=config)

    if server_strategy == "fedadam":
        init_params = _make_initial_parameters(rc)
        strategy = FedAdamBest(
            fraction_fit=fraction_fit,
            fraction_evaluate=fraction_evaluate,
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            fit_metrics_aggregation_fn=macro_average_metrics,
            evaluate_metrics_aggregation_fn=macro_average_metrics,
            total_rounds=num_rounds,
            select_key=select_key,
            initial_parameters=init_params,
            eta=float(rcget(rc, "fedadam_eta", 1e-3)),
            eta_l=float(rcget(rc, "fedadam_eta_l", 0.0)),
            beta_1=float(rcget(rc, "fedadam_beta1", 0.9)),
            beta_2=float(rcget(rc, "fedadam_beta2", 0.99)),
            tau=float(rcget(rc, "fedadam_tau", 1e-9)),
        )
    else:
        init_params = None
        if str(rcget(rc, "use_server_init", "false")).lower() in ("true", "1", "yes"):
            init_params = _make_initial_parameters(rc)
        select_from = str(rcget(rc, "select_from", "evaluate")).lower()

        strategy = FedAvgBest(
            fraction_fit=fraction_fit,
            fraction_evaluate=0.0, 
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=0,
            min_available_clients=min_available_clients,
            fit_metrics_aggregation_fn=macro_average_metrics,
            evaluate_metrics_aggregation_fn=macro_average_metrics,
            total_rounds=num_rounds,
            select_key=select_key,
            initial_parameters=init_params,
            select_from=select_from, 
        )

    strategy.client_dataset_map = dataset_map
    config = ServerConfig(num_rounds=num_rounds)
    return ServerAppComponents(strategy=strategy, config=config)


app = ServerApp(server_fn=server_fn)
