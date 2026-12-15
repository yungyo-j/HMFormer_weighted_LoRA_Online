from data_provider.data_factory import data_provider
from utils.tools import EarlyStopping, adjust_learning_rate, visual, vali, test
from tqdm import tqdm
from models.PatchTST import PatchTST
# GPT4TS baseline은 transformers 패키지를 요구하며 HMformer 재현에는 불필요.
# 미설치 환경에서도 HMformer가 돌아가도록 선택적 import 처리 (원본 대비 이 부분만 수정).
try:
    from models.GPT4TS import GPT4TS
except Exception:
    GPT4TS = None
from models.DLinear import DLinear
from models.HMformer_v3_weight import HMformer   # v3: 가중합 버전 (원본 models/HMformer.py 는 그대로)


import numpy as np
import torch
import torch.nn as nn
from torch import optim

import os
import time

import warnings
import matplotlib.pyplot as plt
import numpy as np

import argparse
import random

warnings.filterwarnings('ignore')

# fix_seed = 2021
# random.seed(fix_seed)
# torch.manual_seed(fix_seed)
# np.random.seed(fix_seed)

parser = argparse.ArgumentParser(description='GPT4TS')

parser.add_argument('--model_id', type=str, required=True, default='test')
parser.add_argument('--checkpoints', type=str, default='./checkpoints/')
parser.add_argument('--seed', type=int, default=2021)

parser.add_argument('--root_path', type=str, default='./dataset/traffic/')
parser.add_argument('--data_path', type=str, default='traffic.csv')
parser.add_argument('--data', type=str, default='custom')
parser.add_argument('--features', type=str, default='M')
parser.add_argument('--freq', type=int, default=1)
parser.add_argument('--target', type=str, default='OT')
parser.add_argument('--embed', type=str, default='timeF')
parser.add_argument('--percent', type=int, default=10)

parser.add_argument('--seq_len', type=int, default=512)
parser.add_argument('--pred_len', type=int, default=96)
parser.add_argument('--label_len', type=int, default=48)

parser.add_argument('--decay_fac', type=float, default=0.75)
parser.add_argument('--learning_rate', type=float, default=0.0001)
parser.add_argument('--batch_size', type=int, default=512)
parser.add_argument('--num_workers', type=int, default=10)
parser.add_argument('--train_epochs', type=int, default=10)
parser.add_argument('--lradj', type=str, default='type1')
parser.add_argument('--patience', type=int, default=3)

parser.add_argument('--gpt_layers', type=int, default=3)
parser.add_argument('--is_gpt', type=int, default=1)
parser.add_argument('--e_layers', type=int, default=3)
parser.add_argument('--d_model', type=int, default=768)
parser.add_argument('--n_heads', type=int, default=16)
parser.add_argument('--d_ff', type=int, default=512)
parser.add_argument('--dropout', type=float, default=0.2)
parser.add_argument('--enc_in', type=int, default=862)
parser.add_argument('--c_out', type=int, default=862)
parser.add_argument('--patch_size', type=int, default=16)
parser.add_argument('--kernel_size', type=int, default=25)

parser.add_argument('--loss_func', type=str, default='mse')
parser.add_argument('--pretrain', type=int, default=1)
parser.add_argument('--freeze', type=int, default=1)
parser.add_argument('--model', type=str, default='model')
parser.add_argument('--stride', type=int, default=8)
parser.add_argument('--max_len', type=int, default=-1)
parser.add_argument('--hid_dim', type=int, default=16)
parser.add_argument('--tmax', type=int, default=10)

parser.add_argument('--itr', type=int, default=3)
parser.add_argument('--cos', type=int, default=0)
parser.add_argument('--ifatten', type=int, default=0)
parser.add_argument('--fusion', type=int, default=2)
# 원본에 --stride 가 위(74행 부근)와 여기 중복 정의되어 argparse 충돌 → 중복 제거

# v3: branch 예측값 가중합 (models/HMformer_v3_weight.py 의 branch_weight 참고)
parser.add_argument('--branch_weight', type=str, default='none', choices=['none', 'softmax', 'free', 'nonneg'],
                    help="none: 단순 합산(원본) / softmax: w=softmax(α), 합 1 / "
                         "free: w 직접 학습, 제약 없음 / nonneg: w 직접 학습, w ≥ 0 만 (합 제약 없음)")
parser.add_argument('--branch_weight_init', type=str, default='1',
                    help="free·nonneg 모드 w 초기값: '1'(단순 합산과 동일) / 'k2'(앞 두 branch 1, 나머지 0) / '1,1,0,0' 처럼 K 개")
parser.add_argument('--alternate', type=str, default='none', choices=['none', 'step', 'epoch', 'two_stage'],
                    help="none: w·Θ 동시 업데이트(기존) / step: 배치마다 w 업데이트→Θ 업데이트 / "
                         "epoch: epoch 마다 번갈아 / two_stage: Θ 먼저 학습 후 w 만 학습")
parser.add_argument('--stage1_epochs', type=int, default=0,
                    help="two_stage 의 1단계(Θ) 최대 epoch 수 (0 이면 train_epochs 의 절반)")
parser.add_argument('--branch_weight_lr', type=float, default=None,
                    help="branch 가중치 전용 학습률 (미지정 시 learning_rate 와 동일)")


args = parser.parse_args()

fix_seed = args.seed
random.seed(fix_seed)
np.random.seed(fix_seed)
torch.manual_seed(fix_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(fix_seed)


SEASONALITY_MAP = {
   "minutely": 1440,
   "10_minutes": 144,
   "half_hourly": 48,
   "hourly": 24,
   "daily": 7,
   "weekly": 1,
   "monthly": 12,
   "quarterly": 4,
   "yearly": 1
}

mses = []
maes = []

for ii in range(args.itr):

    setting = '{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_gl{}_df{}_eb{}_itr{}'.format(args.model_id, 336, args.label_len, args.pred_len,
                                                                    args.d_model, args.n_heads, args.e_layers, args.gpt_layers, 
                                                                    args.d_ff, args.embed, ii)
    path = os.path.join(args.checkpoints, setting)
    if not os.path.exists(path):
        os.makedirs(path)

    if args.freq == 0:
        args.freq = 'h'

    train_data, train_loader = data_provider(args, 'train')
    vali_data, vali_loader = data_provider(args, 'val')
    test_data, test_loader = data_provider(args, 'test')

    if args.freq != 'h':
        args.freq = SEASONALITY_MAP[test_data.freq]
        print("freq = {}".format(args.freq))

    # 이식성: GPU 있으면 cuda:0, 없으면 cpu (원본은 cuda:0 하드코딩)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    time_now = time.time()
    train_steps = len(train_loader)
    if args.model == 'HMformer':
        model = HMformer(args, device)
        model.to(device)
    elif args.model == 'PatchTST':
        model = PatchTST(args, device)
        model.to(device)
    elif args.model == 'DLinear':
        model = DLinear(args, device)
        model.to(device)
    else:
        model = GPT4TS(args, device)
    # mse, mae = test(model, test_data, test_loader, args, device, ii)

    # v3: branch 가중치만 별도 학습률 (lr_scale = 가중치 학습률 / 기본 학습률, 스케줄 후에도 이 비율 유지)
    bw_params = [p for n, p in model.named_parameters() if n.startswith('branch_')]
    other_params = [p for n, p in model.named_parameters() if not n.startswith('branch_')]
    param_groups = [{'params': other_params, 'lr': args.learning_rate, 'lr_scale': 1.0}]
    if bw_params:
        bw_lr = args.branch_weight_lr if args.branch_weight_lr is not None else args.learning_rate
        param_groups.append({'params': bw_params, 'lr': bw_lr, 'lr_scale': bw_lr / args.learning_rate})
        print("branch_weight = {} (학습률 {}, 기본 학습률의 {:g}배)".format(
            args.branch_weight, bw_lr, bw_lr / args.learning_rate))
    # w 와 Θ(나머지 파라미터) 업데이트 방식 (--alternate)
    #   none      : 같은 optimizer 로 매 step w·Θ 동시에 (기존 방식)
    #   step      : 매 배치마다 ① Θ 고정, ∂L/∂w 로 w 업데이트 → ② w 고정, ∂L/∂Θ 로 Θ 업데이트
    #   epoch     : epoch 마다 번갈아 (홀수 epoch: Θ 만, 짝수 epoch: w 만)
    #   two_stage : 1단계 w 고정하고 Θ 만 학습 → 2단계 Θ 고정하고 w 만 학습
    mode = args.alternate if bw_params else 'none'
    w_optim = None
    if mode == 'none':
        model_optim = torch.optim.Adam(param_groups, lr=args.learning_rate)
        optims = [model_optim]
    else:
        model_optim = torch.optim.Adam(param_groups[:1], lr=args.learning_rate)        # Θ 전용
        w_optim = torch.optim.Adam(param_groups[1:], lr=param_groups[1]['lr'])          # w 전용
        optims = [model_optim, w_optim]
        print("alternate = {}, w 초기값 = {}".format(
            mode, [round(v, 4) for v in model.get_branch_weights().detach().cpu().tolist()]))
    stage1_epochs = args.stage1_epochs if args.stage1_epochs > 0 else max(args.train_epochs // 2, 1)
    stage = 1
    if mode == 'two_stage':
        print("two_stage: 1단계(Θ 만) 최대 {} epoch → 2단계(w 만) 나머지 epoch".format(stage1_epochs))

    early_stopping = EarlyStopping(patience=args.patience, verbose=True)
    if args.loss_func == 'mse':
        criterion = nn.MSELoss()
    elif args.loss_func == 'smape':
        class SMAPE(nn.Module):
            def __init__(self):
                super(SMAPE, self).__init__()
            def forward(self, pred, true):
                return torch.mean(200 * torch.abs(pred - true) / (torch.abs(pred) + torch.abs(true) + 1e-8))
        criterion = SMAPE()

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(model_optim, T_max=args.tmax, eta_min=1e-8)

    def update(phase, bx, by):
        """한 번 업데이트. phase: 'both'(w·Θ 동시) / 'theta'(Θ 만, w 고정) / 'w'(w 만, Θ 고정)"""
        for opt in optims:
            opt.zero_grad()
        if phase == 'w':
            model.eval()        # Θ 고정: dropout·BatchNorm 도 고정해 branch 예측값 ŷ_k 를 그대로 둔 채 w 만 맞춤
        out = model(bx, ii)[:, -args.pred_len:, :]
        loss = criterion(out, by)
        loss.backward()
        if phase == 'w':
            w_optim.step()      # ∂L/∂w 로 w 만
            model.train()
        else:
            model_optim.step()  # 'theta': ∂L/∂Θ 로 Θ 만 / 'both': w·Θ 함께 (같은 optimizer)
        if phase in ('w', 'both') and hasattr(model, 'project_branch_weights'):
            model.project_branch_weights()   # nonneg: w 업데이트 직후 음수를 0 으로 (w ≥ 0)
        return loss.item()

    for epoch in range(args.train_epochs):

        iter_count = 0
        train_loss = []
        epoch_time = time.time()
        if mode == 'step':
            phases = ['w', 'theta']
        elif mode == 'epoch':
            phases = ['w'] if epoch % 2 == 1 else ['theta']
        elif mode == 'two_stage':
            phases = ['theta'] if stage == 1 else ['w']
        else:
            phases = ['both']
        print("Epoch: {} 업데이트 대상 = {}".format(epoch + 1, " → ".join(phases)))

        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(enumerate(train_loader)):

            iter_count += 1
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)[:, -args.pred_len:, :]

            for ph in phases:
                loss_v = update(ph, batch_x, batch_y)
            train_loss.append(loss_v)

            if (i + 1) % 1000 == 0:
                print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss_v))
                speed = (time.time() - time_now) / iter_count
                left_time = speed * ((args.train_epochs - epoch) * train_steps - i)
                print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                iter_count = 0
                time_now = time.time()

        print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))

        train_loss = np.average(train_loss)
        vali_loss = vali(model, vali_data, vali_loader, criterion, args, device, ii)
        print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f}".format(
            epoch + 1, train_steps, train_loss, vali_loss))

        if args.cos:
            scheduler.step()
            print("lr = {:.10f}".format(model_optim.param_groups[0]['lr']))
        else:
            for opt in optims:
                adjust_learning_rate(opt, epoch + 1, args)
                # adjust_learning_rate 는 모든 그룹을 같은 학습률로 덮어씀 → 그룹별 비율(lr_scale) 다시 적용
                for g in opt.param_groups:
                    g['lr'] = g['lr'] * g.get('lr_scale', 1.0)
        if hasattr(model, 'get_branch_weights') and model.get_branch_weights() is not None:
            print("Epoch: {} branch_weight = {}".format(
                epoch + 1, [round(v, 4) for v in model.get_branch_weights().detach().cpu().tolist()]))
        early_stopping(vali_loss, model, path)
        if mode == 'two_stage' and stage == 1 and (epoch + 1 >= stage1_epochs or early_stopping.early_stop):
            # 1단계 끝 → 가장 좋았던 Θ 를 불러와 고정하고 2단계(w 만) 시작
            #   early stopping 의 최고 기록은 유지 → 2단계에서 더 좋아질 때만 체크포인트 갱신
            model.load_state_dict(torch.load(path + '/' + 'checkpoint.pth'))
            stage = 2
            early_stopping.counter = 0
            early_stopping.early_stop = False
            print("two_stage: 1단계(Θ) 종료 → 2단계(w 만 학습) 시작")
            continue
        if early_stopping.early_stop:
            print("Early stopping")
            break

    best_model_path = path + '/' + 'checkpoint.pth'
    model.load_state_dict(torch.load(best_model_path))
    print("checkpoint_path = {}".format(os.path.abspath(best_model_path)))   # 학습된 가중치가 들어 있는 사전학습 모델
    print("------------------------------------")
    if hasattr(model, 'reset_branch_stats'):
        model.reset_branch_stats()          # 테스트 데이터에서의 기여도만 집계
    mse, mae = test(model, test_data, test_loader, args, device, ii)
    if hasattr(model, 'get_branch_stats'):
        st = model.get_branch_stats()       # best checkpoint 기준
        fmt = lambda xs: "[" + ", ".join("{:.4f}".format(v) for v in xs) + "]"
        print("branch_weight = {}".format(fmt(st['weight'])))
        if st['norm'] is not None:
            print("branch_norm = {}".format(fmt(st['norm'])))      # 평균 ‖w_k · ŷ_k‖ (정규화된 값 기준)
            print("branch_share = {}".format(fmt(st['share'])))    # 기여 비율(%)
    mses.append(mse)
    maes.append(mae)

mses = np.array(mses)
maes = np.array(maes)
print("mse_mean = {:.4f}, mse_std = {:.4f}".format(np.mean(mses), np.std(mses)))
print("mae_mean = {:.4f}, mae_std = {:.4f}".format(np.mean(maes), np.std(maes)))