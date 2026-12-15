"""Four-method online transfer evaluation for pretrained HMformer_v3_weight.

Usage: python online_weight_runner.py --config online_weight_manifest.json --dry-run
       python online_weight_runner.py --config online_weight_manifest.json --job ETTh1_to_ETTh2 --max-updates 2

Never uses future target observations in fitting/scaling/online training.
Exact pretrained weights (including branch_w) are loaded with strict=True.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from online_weight_data import TargetData, ChannelWindowDataset, default_first_test_start

# This is the identical pretraining model file, placed in models/ as instructed.
from models.HMformer_v3_weight import HMformer

# METHODS = ('zeroshot', 'lora_fixed_w', 'lora_train_w', 'fullft')
METHODS = ('zeroshot', 'lora_fixed_w', 'fullft')
HEADERS = (
    'job', 'source_dataset', 'target_dataset', 'seed', 'update', 'mode',
    'train_start', 'train_end', 'test_start', 'test_end', 'window_size',
    'batch_size', 'train_epochs', 'learning_rate', 'branch_weight_lr',
    'mse', 'mae', 'train_seconds', 'eval_seconds', 'optimizer_steps',
    'branch_weights', 'source_checkpoint', 'online_checkpoint',
)


class LoRALinear(nn.Module):
    def __init__(self, base_layer, rank=4, alpha=8):
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scaling = alpha / rank
        self.lora_A = nn.Linear(base_layer.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base_layer.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=np.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.base(x) + self.scaling * self.lora_B(self.lora_A(x))


def apply_lora(model, rank, alpha):
    for p in model.parameters():
        p.requires_grad_(False)
    for encoder in model.encoders:
        for layer in encoder.attn_layers:
            a = layer.attention
            a.query_projection = LoRALinear(a.query_projection, rank, alpha)
            a.value_projection = LoRALinear(a.value_projection, rank, alpha)
    return model


def freeze_bn(model):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.eval()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_config(job, n_channels):
    defaults = dict(seq_len=512, label_len=48, pred_len=96, d_model=32,
                    d_ff=64, n_heads=4, e_layers=3, gpt_layers=3, fusion=4,
                    patch_size=16, stride=8, dropout=0.2, embed='timeF',
                    ifatten=0, branch_weight='nonneg', branch_weight_init='k2',
                    freq='h', enc_in=n_channels, c_out=n_channels)
    defaults.update(job.get('model', {}))
    if defaults['branch_weight'] == 'none':
        raise ValueError('The requested four methods require pretrained learnable branch weights')
    if defaults['ifatten'] != 0:
        raise ValueError('Set ifatten=0 for a single forecast tensor')
    return SimpleNamespace(**defaults)


def load_model(job, n_channels, checkpoint, mode, device, source, rank, alpha):
    cfg = model_config(job, n_channels)
    model = HMformer(cfg, device).to(device)
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f'Missing checkpoint for {job["id"]}, method={mode}: {checkpoint}')
    state = torch.load(checkpoint, map_location=device)
    if not isinstance(state, dict):
        raise TypeError(f'Expected checkpoint state_dict: {checkpoint}')
    if mode.startswith('lora'):
        if source:
            model.load_state_dict(state, strict=True)
            apply_lora(model, rank, alpha)
        else:
            apply_lora(model, rank, alpha)
            model.load_state_dict(state, strict=True)
        if mode == 'lora_train_w':
            for p in model.branch_parameters():
                p.requires_grad_(True)
    else:
        model.load_state_dict(state, strict=True)
        for p in model.parameters():
            p.requires_grad_(mode == 'fullft')
    if model.get_branch_weights() is None:
        raise RuntimeError('Branch weights missing from the checkpoint/model')
    return model.to(device)


def train_one_update(model, mode, dataset, job, device, seed, update):
    if mode == 'zeroshot':
        return 0.0, 0
    bs = int(job.get('batch_size', 128))
    loader = DataLoader(dataset, batch_size=bs, shuffle=True,
                        drop_last=bool(job.get('drop_last', True)),
                        num_workers=int(job.get('num_workers', 0)),
                        generator=torch.Generator().manual_seed(seed + 100000 * update))
    if len(loader) == 0:
        raise ValueError('No training batches: decrease batch_size or use drop_last=false')
    lr = float(job.get('learning_rate', 1e-4))
    bw_lr = float(job.get('branch_weight_lr', 0.01))
    theta = [p for n, p in model.named_parameters() if not n.startswith('branch_') and p.requires_grad]
    bw = [p for n, p in model.named_parameters() if n.startswith('branch_') and p.requires_grad]
    if not theta:
        raise RuntimeError('No trainable backbone/LoRA parameters')
    theta_opt = torch.optim.Adam(theta, lr=lr)
    w_opt = torch.optim.Adam(bw, lr=bw_lr) if bw else None
    if mode in ('fullft', 'lora_train_w') and not bw:
        raise RuntimeError(f'{mode} requires trainable branch parameters')
    n_steps = 0
    t0 = time.perf_counter()
    for epoch in range(int(job.get('train_epochs', 5))):
        model.train()
        if mode.startswith('lora'):
            freeze_bn(model)
        ep0 = time.perf_counter()
        for batch_x, batch_y in loader:
            x = batch_x.to(device, dtype=torch.float32)
            y = batch_y.to(device, dtype=torch.float32)
            if w_opt is not None:
                # Same two-pass, same-batch alternation as 1103 weight pretrain.
                # W-phase uses eval() to fix dropout and BatchNorm buffers.
                model.eval()
                theta_opt.zero_grad(set_to_none=True)
                w_opt.zero_grad(set_to_none=True)
                loss_w = nn.functional.mse_loss(model(x, 0), y)
                loss_w.backward()
                w_opt.step()
                model.project_branch_weights()
                model.train()
                if mode.startswith('lora'):
                    freeze_bn(model)
                n_steps += 1
            theta_opt.zero_grad(set_to_none=True)
            if w_opt is not None:
                w_opt.zero_grad(set_to_none=True)
            loss_theta = nn.functional.mse_loss(model(x, 0), y)
            loss_theta.backward()
            theta_opt.step()
            n_steps += 1
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        print(f'Epoch: {epoch+1} cost time: {time.perf_counter()-ep0:.4f}', flush=True)
        # Epoch-based LR schedule follows pretraining type1 after epoch 3.
        # Scale both optimizers proportionally (w LR stays 100x when default).
        if job.get('lr_schedule', 'type1') == 'type1':
            factor = 1.0 if epoch + 1 <= 3 else 0.9 ** (epoch + 1 - 3)
            for pg in theta_opt.param_groups:
                pg['lr'] = lr * factor
            if w_opt is not None:
                for pg in w_opt.param_groups:
                    pg['lr'] = bw_lr * factor
    return time.perf_counter() - t0, n_steps


@torch.no_grad()
def evaluate(model, dataset, job, device):
    loader = DataLoader(dataset, batch_size=int(job.get('eval_batch_size', 128)),
                        shuffle=False, drop_last=False,
                        num_workers=int(job.get('num_workers', 0)))
    model.eval()
    model.reset_branch_stats()
    sum_sq = sum_abs = 0.0
    count = 0
    t0 = time.perf_counter()
    for x, y in loader:
        x = x.to(device, dtype=torch.float32)
        y = y.to(device, dtype=torch.float32)
        pred = model(x, 0)
        error = (pred - y).detach()
        sum_sq += error.square().double().sum().item()
        sum_abs += error.abs().double().sum().item()
        count += error.numel()
    if count == 0:
        raise RuntimeError('No test predictions')
    weights = model.get_branch_weights()
    return (sum_sq/count, sum_abs/count, time.perf_counter()-t0,
            json.dumps([float(v) for v in weights.detach().cpu().tolist()]))


def load_csv(path):
    if not path.is_file():
        return []
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(HEADERS):
            raise ValueError(f'CSV header mismatch: {path} (do not mix experiments)')
        return list(reader)


def atomic_write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.online-results-', suffix='.csv', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=HEADERS)
            writer.writeheader()
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_checkpoint(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.pth.tmp')
    torch.save(model.state_dict(), temporary)
    os.replace(temporary, path)


def ckpt_path(root, method, u, seed):
    return root / 'checkpoints' / method / f'update_{u:04d}' / f'seed_{seed}.pth'


def all_rows_ready(rows, job_id, mode, u, seeds):
    rs = [r for r in rows if r['job'] == job_id and r['mode'] == mode and int(r['update']) == u]
    return len(rs) == len(seeds) and {int(r['seed']) for r in rs} == set(seeds)


def checkpoints_ready(root, mode, u, seeds):
    return all(ckpt_path(root, mode, u, seed).is_file() for seed in seeds)


def run_job(job, args, device):
    jid = job['id']
    root = Path(args.output_dir) / jid
    result_path = root / 'metrics.csv'
    # Guard against accidental resume of a different scientific protocol.
    signature = hashlib.sha256(json.dumps(job, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
    signature_file = root / 'job_config.sha256'
    if signature_file.is_file():
        if signature_file.read_text(encoding='utf-8').strip() != signature:
            raise ValueError(f'{jid}: job configuration changed. Use a NEW job id/output directory; do not resume incompatible checkpoints.')
    elif not args.dry_run:
        root.mkdir(parents=True, exist_ok=True)
        signature_file.write_text(signature + '\n', encoding='utf-8')
    target = TargetData(job['target_csv'], target=job.get('target_column', 'OT'),
                        scaler_end=job.get('scaler_end'), data_kind=job.get('data_kind', 'custom'))
    S = int(job.get('model', {}).get('seq_len', 512))
    P = int(job.get('model', {}).get('pred_len', 96))
    window_size = int(job['window_size'])
    update_steps = int(job['update_steps'])
    first_start = int(job.get('first_test_start') or default_first_test_start(
        job.get('data_kind', 'custom'), target.n_rows))
    if window_size < S + P:
        raise ValueError(f'{jid}: window_size={window_size} must >= seq_len+pred_len={S+P}')
    if first_start < window_size or first_start <= target.scaler_end:
        raise ValueError(f'{jid}: first_test_start={first_start} must be >= window_size '
                         f'and greater than scaler_end={target.scaler_end}')
    n_updates = (target.n_rows - P - first_start) // update_steps + 1
    if n_updates <= 0:
        raise ValueError(f'{jid}: target does not contain a full prediction horizon')
    n_updates = min(n_updates, int(args.max_updates)) if args.max_updates else n_updates
    seeds = [int(s) for s in job['seeds']]
    if len(seeds) != len(set(seeds)):
        raise ValueError(f'{jid}: duplicate seeds')
    srcs = {int(k): str(v) for k, v in job['checkpoint_by_seed'].items()}
    if not set(seeds).issubset(srcs):
        raise ValueError(f'{jid}: missing source checkpoints for seeds {sorted(set(seeds)-set(srcs))}')
    print(f'\n== {jid}: {job["source_dataset"]} -> {job["target_dataset"]} '
          f'n={target.n_rows}, channels={target.n_channels}, scaler_fit=[0:{target.scaler_end}), '
          f'window={window_size}, step={update_steps}, horizon={P}, total_updates={n_updates} ==', flush=True)
    if args.dry_run:
        for seed in seeds:
            print(f'  seed={seed} source={srcs[seed]}')
        print('  first train/test ranges:', (first_start-window_size, first_start),
              (first_start, first_start+P))
        return
    for s in seeds:
        if not Path(srcs[s]).is_file():
            raise FileNotFoundError(f'{jid}: source checkpoint missing seed={s}: {srcs[s]}')
    rows = load_csv(result_path)
    key = lambda r: (r['job'], r['mode'], int(r['update']), int(r['seed']))
    saved = {key(r): r for r in rows}
    for mode in (args.modes or METHODS):
        # Each method has a separate model trajectory / optimizer state reset each day.
        # Find the latest complete result AND checkpoint; old checkpoints may be pruned.
        complete = [u for u in range(1, n_updates+1)
                    if all_rows_ready(list(saved.values()), jid, mode, u, seeds)
                    and (mode == 'zeroshot' or checkpoints_ready(root, mode, u, seeds))]
        start = max(complete, default=0) + 1
        if mode == 'zeroshot':
            # No checkpoint needed; skip completed days.
            pass
        print(f'[{jid}/{mode}] starting update {start}/{n_updates}', flush=True)
        for u in range(start, n_updates+1):
            test_start = first_start + (u-1)*update_steps
            test_end = test_start + P  # one prediction origin per day; overlap across days is intentional
            train_start, train_end = test_start-window_size, test_start
            train_set = ChannelWindowDataset(target, train_start, train_end, S, P)
            test_set = ChannelWindowDataset(target, test_start-S, test_end, S, P)
            new_rows = []
            for seed in seeds:
                set_seed(seed)
                is_source = mode == 'zeroshot' or u == 1
                source_ckpt = srcs[seed] if is_source else str(ckpt_path(root, mode, u-1, seed))
                model = load_model(job, target.n_channels, source_ckpt, mode, device, is_source,
                                   int(job.get('lora_rank', 4)), float(job.get('lora_alpha', 8)))
                secs, steps = train_one_update(model, mode, train_set, job, device, seed, u)
                mse, mae, eval_secs, weights = evaluate(model, test_set, job, device)
                next_ck = ckpt_path(root, mode, u, seed) if mode != 'zeroshot' else None
                if next_ck is not None:
                    write_checkpoint(model, next_ck)
                entry = dict(job=jid, source_dataset=job['source_dataset'],
                             target_dataset=job['target_dataset'], seed=seed, update=u,
                             mode=mode, train_start=train_start, train_end=train_end,
                             test_start=test_start, test_end=test_end, window_size=window_size,
                             batch_size=job.get('batch_size',128), train_epochs=job.get('train_epochs',5),
                             learning_rate=job.get('learning_rate',1e-4),
                             branch_weight_lr=job.get('branch_weight_lr',0.01),
                             mse=mse, mae=mae, train_seconds=secs, eval_seconds=eval_secs,
                             optimizer_steps=steps, branch_weights=weights,
                             source_checkpoint=srcs[seed],
                             online_checkpoint=str(next_ck) if next_ck is not None else '')
                new_rows.append({k: entry[k] for k in HEADERS})
                print(f'  update={u} seed={seed} {mode}: MSE={mse:.6f} MAE={mae:.6f} '
                      f'train={secs:.2f}s steps={steps} w={weights}', flush=True)
                del model
            for row in new_rows:
                saved[key(row)] = row
            atomic_write_csv(result_path, sorted(saved.values(), key=lambda r:
                (r['mode'], int(r['update']), int(r['seed']))))
            if mode != 'zeroshot' and u > 1:
                keep_every = int(args.keep_every)
                if keep_every <= 0 or (u-1) % keep_every != 0:
                    for seed in seeds:
                        old = ckpt_path(root, mode, u-1, seed)
                        old.unlink(missing_ok=True)
                    try:
                        ckpt_path(root, mode, u-1, seeds[0]).parent.rmdir()
                    except OSError:
                        pass
            print(f'[Saved] {jid}/{mode} update={u} → {result_path}', flush=True)
    print(f'Completed job {jid}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--job', default=None)
    ap.add_argument('--output-dir', default='./result/online_weight_v2')
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--max-updates', type=int, default=None, help='First N online updates only (pilot)')
    ap.add_argument('--keep-every', type=int, default=30, help='Retain every N-th checkpoint for forgetting tests; 0 = rolling only')
    ap.add_argument('--modes', nargs='+', choices=METHODS, default=None)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    jobs = cfg['jobs']
    # Relative paths in manifest are relative to manifest location, not shell CWD.
    for j in jobs:
        for k in ('target_csv',):
            p = Path(j[k]).expanduser()
            if not p.is_absolute():
                j[k] = str((cfg_path.parent / p).resolve())
        j['checkpoint_by_seed'] = {
            k: str((cfg_path.parent / Path(v)).resolve()) if v and not Path(v).is_absolute() else v
            for k,v in j['checkpoint_by_seed'].items()
        }
    selected = [j for j in jobs if args.job is None or j['id'] == args.job]
    if not selected:
        raise ValueError(f'No job matching {args.job}')
    device = torch.device(args.device)
    for job in selected:
        run_job(job, args, device)


if __name__ == '__main__':
    main()
