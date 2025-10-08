import random

from TSMambaFL.data_provider.data_factory import data_provider
from TSMambaFL.utils.tools import EarlyStopping, adjust_learning_rate, visual
from TSMambaFL.utils.metrics import metric
from TSMambaFL.experiments.exp_basic import Exp_Basic

import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F
import os
import time
import warnings
import numpy as np

warnings.filterwarnings('ignore')

def _hann_window(T, device, dtype):
    n = torch.arange(T, device=device, dtype=dtype)
    return 0.5 - 0.5 * torch.cos(2 * torch.pi * n / (T - 1))

@torch.no_grad()
def _dominant_freq_bins(y_bt, min_bin=1):
    Y = torch.fft.rfft(y_bt, dim=1)        
    mag = Y.abs()
    mag[:, 0] = 0.0                         
    k = mag.argmax(dim=1).clamp_min(min_bin) 
    conf = (mag.gather(1, k.unsqueeze(1)).squeeze(1) /
            mag[:, 1:].mean(dim=1).clamp_min(1e-6))
    return k, conf

def lpf_hpf_stable(x, y_ref=None, mode="adaptive", frac=0.15, widen=1.2, conf_thr=5.0):
    assert x.dim() == 3, "expect x:[B,T,C]"
    B, T, C = x.shape
    dev, dt = x.device, x.dtype
    w = _hann_window(T, dev, dt).view(1, T, 1)
    xw = x * w
    X = torch.fft.rfft(xw, dim=1)      
    Hf = X.shape[1]
    if mode == "fixed":
        k_cut = max(1, int(Hf * float(frac)))
    else:
        y0 = y_ref if y_ref is not None else x
        y_bt = y0.mean(dim=2)          
        k_star, conf = _dominant_freq_bins(y_bt, min_bin=1) 
        k0 = int(k_star.median().item())    
        if (conf.mean() < float(conf_thr)) or (k0 < 1):
            k_cut = max(1, int(Hf * float(frac)))
        else:
            k_cut = max(1, int(float(widen) * k0))
    k_cut = min(k_cut, Hf - 1)
    mask = torch.zeros_like(X)
    mask[:, :k_cut + 1, :] = 1
    LPw = torch.fft.irfft(X * mask, n=T, dim=1) 
    HP = x - LPw
    return LPw, HP


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def _select_criterion(self):
        return nn.MSELoss()

    def _forward_with_aux(self, model_fn, batch_x, batch_x_mark, dec_inp, batch_y_mark, train_flag: bool):
        out = model_fn(batch_x, batch_x_mark, dec_inp, batch_y_mark, train=train_flag)
        aux = None

        if isinstance(out, (tuple, list)):
            if len(out) == 3:
                outputs, loss_reg, aux = out
            elif len(out) == 2:
                outputs, loss_reg = out
            else:
                outputs = out[0]
                loss_reg = torch.tensor(0.0, device=self.device)
        else:
            outputs = out
            loss_reg = torch.tensor(0.0, device=self.device)

        if self.args.output_attention and isinstance(outputs, (tuple, list)):
            outputs = outputs[0]

        return outputs, loss_reg, aux

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                model_fn = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs, loss_reg, _ = self._forward_with_aux(model_fn, batch_x, batch_x_mark, dec_inp, batch_y_mark, train_flag=False)
                else:
                    outputs, loss_reg, _ = self._forward_with_aux(model_fn, batch_x, batch_x_mark, dec_inp, batch_y_mark, train_flag=False)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()
                loss = criterion(pred, true)
                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        use_amp = bool(self.args.use_amp)
        scaler = torch.cuda.amp.GradScaler() if use_amp else None

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()

            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                dec_tail = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp  = torch.cat([batch_y[:, :self.args.label_len, :], dec_tail], dim=1).float().to(self.device)

                model_fn = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model

                if use_amp:
                    with torch.cuda.amp.autocast():
                        outputs, loss_reg, aux = self._forward_with_aux(model_fn, batch_x, batch_x_mark, dec_inp, batch_y_mark, train_flag=True)
                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]                
                        y_true  = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)  

                        L_main = F.mse_loss(outputs, y_true)

                        L_g_low = torch.tensor(0.0, device=self.device)
                        L_l_hi  = torch.tensor(0.0, device=self.device)
                        if getattr(self.args, "bandloss_enabled", True) and isinstance(aux, dict):
                            LP_y, HP_y = lpf_hpf_stable(
                                y_true, y_ref=y_true,
                                mode=getattr(self.args, "band_mode", "adaptive"),
                                frac=float(getattr(self.args, "band_frac", 0.15)),
                                widen=float(getattr(self.args, "band_widen", 1.2)),
                                conf_thr=float(getattr(self.args, "band_conf_thr", 5.0)),
                            )
                            g_pred = aux.get("global_pred", None)
                            l_pred = aux.get("local_pred",  None)
                            if g_pred is not None and l_pred is not None:
                                if g_pred.shape != outputs.shape:
                                    g_pred = g_pred[:, -self.args.pred_len:, f_dim:]
                                if l_pred.shape != outputs.shape:
                                    l_pred = l_pred[:, -self.args.pred_len:, f_dim:]
                                LP_g, _  = lpf_hpf_stable(
                                    g_pred, y_ref=y_true,
                                    mode=getattr(self.args, "band_mode", "adaptive"),
                                    frac=float(getattr(self.args, "band_frac", 0.15)),
                                    widen=float(getattr(self.args, "band_widen", 1.2)),
                                    conf_thr=float(getattr(self.args, "band_conf_thr", 5.0)),
                                )
                                _,  HP_l = lpf_hpf_stable(
                                    l_pred,  y_ref=y_true,
                                    mode=getattr(self.args, "band_mode", "adaptive"),
                                    frac=float(getattr(self.args, "band_frac", 0.15)),
                                    widen=float(getattr(self.args, "band_widen", 1.2)),
                                    conf_thr=float(getattr(self.args, "band_conf_thr", 5.0)),
                                )
                                L_g_low = F.mse_loss(LP_g, LP_y)
                                L_l_hi  = F.mse_loss(HP_l, HP_y)

                        L_reg = loss_reg.mean() if torch.is_tensor(loss_reg) else torch.tensor(0.0, device=self.device)
                        loss = L_main \
                            + float(getattr(self.args, "lambda_g_low", 0.5)) * L_g_low \
                            + float(getattr(self.args, "lambda_l_hi",  2.0)) * L_l_hi \
                            + float(self.args.lamb) * L_reg
                else:
                    outputs, loss_reg, aux = self._forward_with_aux(model_fn, batch_x, batch_x_mark, dec_inp, batch_y_mark, train_flag=True)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    y_true  = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                    L_main = F.mse_loss(outputs, y_true)

                    L_g_low = torch.tensor(0.0, device=self.device)
                    L_l_hi  = torch.tensor(0.0, device=self.device)

                    if getattr(self.args, "bandloss_enabled", True) and isinstance(aux, dict):
                        LP_y, HP_y = lpf_hpf_stable(
                            y_true, y_ref=y_true,
                            mode=getattr(self.args, "band_mode", "adaptive"),
                            frac=float(getattr(self.args, "band_frac", 0.15)),
                            widen=float(getattr(self.args, "band_widen", 1.2)),
                            conf_thr=float(getattr(self.args, "band_conf_thr", 5.0)),
                        )
                        g_pred = aux.get("global_pred", None)
                        l_pred = aux.get("local_pred",  None)
                        if g_pred is not None and l_pred is not None:
                            if g_pred.shape != outputs.shape:
                                g_pred = g_pred[:, -self.args.pred_len:, f_dim:]
                            if l_pred.shape != outputs.shape:
                                l_pred = l_pred[:, -self.args.pred_len:, f_dim:]
                            LP_g, _  = lpf_hpf_stable(
                                g_pred, y_ref=y_true,
                                mode=getattr(self.args, "band_mode", "adaptive"),
                                frac=float(getattr(self.args, "band_frac", 0.15)),
                                widen=float(getattr(self.args, "band_widen", 1.2)),
                                conf_thr=float(getattr(self.args, "band_conf_thr", 5.0)),
                            )
                            _,  HP_l = lpf_hpf_stable(
                                l_pred,  y_ref=y_true,
                                mode=getattr(self.args, "band_mode", "adaptive"),
                                frac=float(getattr(self.args, "band_frac", 0.15)),
                                widen=float(getattr(self.args, "band_widen", 1.2)),
                                conf_thr=float(getattr(self.args, "band_conf_thr", 5.0)),
                            )
                            L_g_low = F.mse_loss(LP_g, LP_y)
                            L_l_hi  = F.mse_loss(HP_l, HP_y)

                    L_reg = loss_reg.mean() if torch.is_tensor(loss_reg) else torch.tensor(0.0, device=self.device)
                    loss  = L_main \
                        + float(getattr(self.args, "lambda_g_low", 0.5)) * L_g_low \
                        + float(getattr(self.args, "lambda_l_hi",  2.0)) * L_l_hi \
                        + float(self.args.lamb) * L_reg

                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print(f"\titers: {i+1}, epoch: {epoch+1} | loss: {loss.item():.7f}")
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print(f"\tspeed: {speed:.4f}s/iter; left time: {left_time:.4f}s")
                    iter_count = 0
                    time_now = time.time()

                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                    if hasattr(self, "on_after_optimizer_step") and callable(self.on_after_optimizer_step):
                        self.on_after_optimizer_step()
                else:
                    loss.backward()
                    model_optim.step()
                    if hasattr(self, "on_after_optimizer_step") and callable(self.on_after_optimizer_step):
                        self.on_after_optimizer_step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss))

            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))
        return self.model

    def test_with_masking(self, setting, test=0, mask_idx=0):
        folder_path = './MASK_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        if os.path.isfile(folder_path + f'metrics_idx{mask_idx}.npy'):
            print('exists')
            import sys; sys.exit(0)

        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting.replace('MASK_',''), 'checkpoint.pth')))

        preds, trues = [], []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_x[:,:,mask_idx] = batch_x[:,:,mask_idx].mean()
                batch_y = batch_y.float().to(self.device)

                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs, loss_reg = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, train=False)[0]
                        else:
                            outputs, loss_reg = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, train=False)
                else:
                    if self.args.output_attention:
                        outputs, loss_reg = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, train=False)[0]
                    else:
                        outputs, loss_reg = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, train=False)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = test_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.squeeze(0)).reshape(shape)

                preds.append(outputs)
                trues.append(batch_y)

        preds = np.array(preds)
        trues = np.array(trues)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        mae1, mse1, rmse1, mape1, mspe1 = metric(np.expand_dims(preds[:,:,mask_idx],-1),
                                                 np.expand_dims(trues[:,:,mask_idx],-1))
        mae2, mse2, rmse2, mape2, mspe2 = metric(preds, trues)
        np.save(folder_path + f'metrics_idx{mask_idx}.npy', np.array([mae1, mse1, rmse1, mape1, mspe1]))
        np.save(folder_path + f'metrics_idx{mask_idx}_total.npy', np.array([mae2, mse2, rmse2, mape2, mspe2]))
        print('saved')

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds, trues = [], []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        model_fn = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
        model_fn.eval()

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs, loss_reg = model_fn(batch_x, batch_x_mark, dec_inp, batch_y_mark, train=False)[0]
                        else:
                            outputs, loss_reg = model_fn(batch_x, batch_x_mark, dec_inp, batch_y_mark, train=False)
                else:
                    if self.args.output_attention:
                        outputs, loss_reg = model_fn(batch_x, batch_x_mark, dec_inp, batch_y_mark, train=False)[0]
                    else:
                        outputs, loss_reg = model_fn(batch_x, batch_x_mark, dec_inp, batch_y_mark, train=False)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = test_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.squeeze(0)).reshape(shape)

                preds.append(outputs)
                trues.append(batch_y)

        preds = np.array(preds)
        trues = np.array(trues)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}'.format(mse, mae))
        with open("result_long_term_forecast.txt", 'a') as f:
            f.write(setting + "  \n")
            f.write('mse:{}, mae:{}'.format(mse, mae))
            f.write('\n\n')

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        return

    def get_input(self, setting):
        test_data, test_loader = self._get_data(flag='test')
        inputs = []
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
            input = batch_x.detach().cpu().numpy()
            inputs.append((input))
        folder_path = './results/' + setting + '/'
        np.save(folder_path + 'input.npy', inputs)

    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))

        preds = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs, loss_reg = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs, loss_reg = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs, loss_reg = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs, loss_reg = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                outputs = outputs.detach().cpu().numpy()
                if pred_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = pred_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                preds.append(outputs)

        preds = np.array(preds).reshape(-1, preds.shape[-2], preds.shape[-1])

        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        np.save(folder_path + 'real_prediction.npy', preds)
        return
