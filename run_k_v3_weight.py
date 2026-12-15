#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
#gpu 0 3966302
#gpu 1 3967906

HMformer v3: branch 예측값 가중합(learnable weight) 실험 실행기 — run_k_v2.py(시드 반복) 기반

    ŷ = Σ_k w_k · ŷ_k   (원본: ŷ = Σ_k ŷ_k)
    w 는 학습 가능한 파라미터 (HMformer_v3_weight.py → models/ 폴더, main_v3_weight.py 와 함께 사용)

기본 설정 (교수님 피드백 반영)
- --branch_weight nonneg : w 를 직접 학습 (∂L/∂w), 제약은 w ≥ 0 만 (합 제약 없음, 매 업데이트 후 음수 → 0)
- --branch_weight_init k2 : 앞 두 branch 1, 나머지 0 (K=4 면 w = [1, 1, 0, 0]) → K=2 와 같은 식에서 시작
- --alternate step       : 배치마다 ① Θ 고정 → w 업데이트 ② w 고정 → Θ 업데이트 (학습 시간 약 2배)
- --branch_weight_lr 0.01 : w 전용 학습률 (나머지 파라미터 Θ 는 1e-4)
- 데이터셋: ETTh1, ETTh2, ETTm1, ETTm2, ECL
- 시드 42, 30, 2021, 2026, 500 / seq_len 512, 초기 patch 16 / stride 8 / 예측길이 96·192·336·720
- epoch 최대 10, early stopping patience 3
- K: --ks 로 직접 지정 (필수). 예) --ks 4

다른 방식 (비교용)
- --branch_weight softmax --alternate none        : 기존 방식 (w = softmax(α), 합 1, 동시 학습)
- --branch_weight nonneg --branch_weight_init 1,1,0.01,0.01 : w3·w4 를 아주 작게 시작 (branch 3·4 도 처음부터 학습)
- --alternate none / epoch / two_stage            : 동시 / epoch 마다 번갈아 / Θ 먼저 → w

사용법:
    python3 run_k_v3_weight.py --ks 4 --dry_run                            # 명령만 출력 (설정 확인)
    nohup python3 -u run_k_v3_weight.py --gpu 1 --ks 4 > run_k_v3.out 2>&1 &
    python3 run_k_v3_weight.py --ks 4 --summary_only                       # 요약만 다시 만들기

GPU 2개로 데이터셋을 나눠서 (결과는 같은 폴더에 모이고, 요약은 마지막에 끝난 쪽이 전체로 만듦):
    nohup python3 -u run_k_v3_weight.py --gpu 0 --ks 4 --datasets ECL,ETTh1 > run_k_v3_gpu0.out 2>&1 &
    nohup python3 -u run_k_v3_weight.py --gpu 1 --ks 4 --datasets ETTm1,ETTm2,ETTh2 > run_k_v3_gpu1.out 2>&1 &
    (둘 다 끝난 뒤 요약을 확실히 하려면: python3 run_k_v3_weight.py --ks 4 --summary_only)

결과 (방식·시드별로 따로 저장)
    weight_results/<방식>/seed_<시드>/   예) weight_results/bw_nonneg_step_initk2/seed_42/
        reproduce_results.csv, k_sweep_summary.csv, branch_weights.csv (w·기여도·체크포인트 경로), logs_reproduce/
    weight_results/<방식>/weight_summary.csv, best_branch_weights.json

중단 후 이어하기: 같은 명령을 다시 실행하면 성공한 실행은 건너뜀 (--fresh 로 처음부터)
"""
import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent          # .../Long-term_Forecasting
MAIN = HERE / "main_v3_weight.py"

# 데이터셋별 설정
#   data      : data_loader 종류
#   csv_names : 파일명 후보(있는 것 사용)
#   dm/dff/nh/bs : d_model / d_ff / n_heads / batch_size
#   K         : 브랜치 수(--fusion)
#   is_ett    : ETT 계열이면 enc_in=7, target=OT 고정
# 근거
#   - ETT/ECL : 지난번 재현과 동일 (ETT: 논문 Table 5 SAFE dk=32, ETTh1/h2 K=2)
#   - Traffic : 논문 본문 K=3, Table 5 SAFE 비교(dk=64/128/256) → D=64
#   - Weather/Solar : 논문에 설정 없음 → 변수 개수 비슷한 데이터셋 기준 추정
#                     (Weather 21변수 → ETT와 동일, Solar 137변수 → ECL과 동일)
#   * 데이터 로더가 채널별 단변량 샘플을 만들기 때문에 batch_size 는 "시계열 1개" 단위.
DATASETS = {
    "ETTh1":   dict(data="ett_h",  csv_names=["ETTh1.csv"],                    dm=32, dff=64,  nh=4, bs=512,  K=2, is_ett=True),
    "ETTh2":   dict(data="ett_h",  csv_names=["ETTh2.csv"],                    dm=32, dff=64,  nh=4, bs=512,  K=2, is_ett=True),
    "ETTm1":   dict(data="ett_m",  csv_names=["ETTm1.csv"],                    dm=32, dff=64,  nh=4, bs=512,  K=2, is_ett=True),
    "ETTm2":   dict(data="ett_m",  csv_names=["ETTm2.csv"],                    dm=32, dff=64,  nh=4, bs=512,  K=2, is_ett=True),
    "ECL":     dict(data="custom", csv_names=["ECL.csv", "electricity.csv"],   dm=64, dff=128, nh=8, bs=4096, K=2, is_ett=False),
    "Traffic": dict(data="custom", csv_names=["traffic.csv", "Traffic.csv"],   dm=64, dff=128, nh=8, bs=4096, K=3, is_ett=False),
    "Weather": dict(data="custom", csv_names=["weather.csv", "Weather.csv"],   dm=32, dff=64,  nh=4, bs=512,  K=2, is_ett=False),
    "Solar":   dict(data="custom", csv_names=["solar.csv", "solar_AL.csv"],    dm=64, dff=128, nh=8, bs=4096, K=2, is_ett=False),
}
DEFAULT_ORDER = "ETTh1,ETTh2,ETTm1,ETTm2,ECL,Traffic,Weather,Solar"
DATASET_DIR_NAMES = ["dataset", "datasets"]


def find_dataset_dir(user_dir):
    if user_dir:
        d = Path(user_dir).resolve()
        if not d.exists():
            sys.exit(f"[오류] 지정한 dataset 폴더가 없습니다: {d}")
        return d
    cands = []
    p = HERE
    for _ in range(6):                      # 스크립트에서 위로 6단계까지 dataset(s) 폴더 탐색
        for n in DATASET_DIR_NAMES:
            cands.append(p / n)
        p = p.parent
    for n in DATASET_DIR_NAMES:
        cands.append(Path.cwd() / n)
    markers = ["ETTh1.csv", "ECL.csv", "electricity.csv", "traffic.csv", "weather.csv"]
    for c in cands:
        c = c.resolve()
        if any((c / m).exists() for m in markers):
            return c
    sys.exit("[오류] dataset(s) 폴더를 못 찾았습니다. --dataset_dir 로 경로를 지정하세요.")


def prepare_solar(ds_dir):
    """solar_AL.txt(헤더/날짜 없음, 10분 간격) → solar.csv(date + 137열) 변환. 이미 있으면 그대로."""
    out = ds_dir / "solar.csv"
    if out.exists() or (ds_dir / "solar_AL.csv").exists():
        return
    src = None
    for n in ["solar_AL.txt", "solar_AL.txt.gz"]:
        if (ds_dir / n).exists():
            src = ds_dir / n
            break
    if src is None:
        return
    import pandas as pd
    print(f"[정보] {src.name} → solar.csv 변환 중...")
    df = pd.read_csv(src, header=None)
    df.columns = [str(i) for i in range(df.shape[1])]
    df.insert(0, "date", pd.date_range("2006-01-01", periods=len(df), freq="10min"))
    df.to_csv(out, index=False)


def check_k(seq_len, patch_size, stride, K):
    """models/HMformer.py 구조상 (seq_len, patch, stride, K) 조합이 돌아가는지 검사.
    브랜치 k 의 patch 개수 n_k 가 (1) 이전 브랜치의 Conv(stride 2) 출력과 같고
    (2) n_k·2^k == 첫 브랜치 patch 개수(=projection 입력 크기) 여야 함."""
    n0 = (seq_len - patch_size) // stride + 2
    prev = None
    for i in range(K):
        p, s = patch_size * 2 ** i, stride * 2 ** i
        padded = seq_len + s
        if p > padded:
            return f"브랜치{i + 1} patch({p}) > 입력+패딩({padded})"
        n = (padded - p) // s + 1
        if n * 2 ** i != n0 or (prev is not None and prev // 2 != n):
            return f"브랜치{i + 1} patch 개수({n}) 불일치 → shape 오류"
        prev = n
    return None


def resolve_csv(ds_dir, names):
    for n in names:
        if (ds_dir / n).exists():
            return ds_dir / n
    return None


def header_cols(csv_path):
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f))


RESULT_HEADER = ["dataset", "seq_len", "K", "pred_len", "mse", "mae"]


def backup(path):
    stamp = time.strftime('%Y%m%d_%H%M%S')
    bak = path.with_name(f"{path.stem}.bak_{stamp}{path.suffix}")
    i = 1
    while bak.exists():                        # 같은 초에 여러 번 백업해도 덮어쓰지 않게
        bak = path.with_name(f"{path.stem}.bak_{stamp}_{i}{path.suffix}")
        i += 1
    path.rename(bak)
    print(f"[정보] 기존 {path.name} → {bak.name} 로 백업")


def load_done(result_csv):
    """기존 결과 CSV 에서 성공한 실행을 읽어옴. {(dataset, seq_len, K, pred_len): (mse, mae)}"""
    done = {}
    if not result_csv.exists():
        return done
    with open(result_csv, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != RESULT_HEADER:
        backup(result_csv)                     # 예전 형식 파일 → 백업 후 새로 시작
        return done
    for r in rows[1:]:
        if len(r) != 6:
            continue
        try:
            done[(r[0], int(r[1]), int(r[2]), int(r[3]))] = (float(r[4]), float(r[5]))
        except ValueError:                     # FAILED 등
            pass
    return done


def split_rows(cfg, csv_path):
    """data_loader 와 같은 방식으로 (train, val, test) 행 수 계산."""
    if cfg["data"] == "ett_h":
        return 12 * 30 * 24, 4 * 30 * 24, 4 * 30 * 24
    if cfg["data"] == "ett_m":
        return 12 * 30 * 24 * 4, 4 * 30 * 24 * 4, 4 * 30 * 24 * 4
    with open(csv_path, "rb") as f:
        n = sum(1 for _ in f) - 1
    n_train, n_test = int(n * 0.7), int(n * 0.2)
    return n_train, n - n_train - n_test, n_test


def run_weight(cfg, rows, enc_in, seq_len, pl):
    """실행 1개의 상대적 계산량(K 제외): 학습 샘플 + 검증/테스트(순전파만, 1/3 가중) × 모델 크기."""
    n_train, n_val, n_test = rows
    train = max(n_train - seq_len - pl + 1, 1) * enc_in
    evals = (max(n_val - pl + 1, 1) + max(n_test - pl + 1, 1)) * enc_in
    return (train + evals / 3) * cfg["dm"] / 32


class ETA:
    """완료된 실행 시간으로 남은 시간 추정. K 별 속도는 측정되면 실측값, 아니면 2^K-1 비례로 추정."""
    def __init__(self, todo):
        self.todo = dict(todo)           # {(name, K, pl): weight}
        self.obs = []                    # (K, weight, seconds)

    def done(self, key, seconds):
        w = self.todo.pop(key)
        self.obs.append((key[1], w, seconds))

    def remaining(self):
        if not self.obs:
            return None
        f = lambda K: 2 ** K - 1
        g = sum(s for _, _, s in self.obs) / sum(w * f(K) for K, w, _ in self.obs)
        rate = {}
        for K in {k for k, _, _ in self.obs}:
            rate[K] = sum(s for k, _, s in self.obs if k == K) / sum(w for k, w, _ in self.obs if k == K)
        return sum(w * rate.get(K, g * f(K)) for (_, K, _), w in self.todo.items())


def fmt_dur(sec):
    sec = int(sec)
    h, m = sec // 3600, sec % 3600 // 60
    return f"{h}시간 {m}분" if h else f"{m}분 {sec % 60}초"


def read_results(result_csv, seq_len):
    """결과 CSV(여러 GPU 실행이 같이 기록)에서 현재 seq_len 의 성공 결과를 읽음. {(dataset, K, pl): (mse, mae)}"""
    return {(n, K, pl): v for (n, sl, K, pl), v in load_done(result_csv).items() if sl == seq_len}


def write_k_summary(result_csv, ks_by_ds, preds, seq_len, out_path, verbose=True):
    """데이터셋·K 별 예측길이별 MSE 와 평균을 정리하고 최적 K 를 표시.
    아직 모든 예측길이가 끝나지 않았으면, 그 데이터셋의 모든 K 가 공통으로 끝낸 예측길이들로만 비교."""
    res = read_results(result_csv, seq_len)
    # 다른 GPU 실행이 맡은 데이터셋도 포함 (결과 CSV 에 있는 것 전부)
    order = list(DATASETS) + [n for n in ks_by_ds if n not in DATASETS]
    names = [n for n in order if any(k[0] == n for k in res)]
    rows, lines = [], []
    for name in names:
        ks = sorted(set(ks_by_ds.get(name, [])) | {K for (n, K, _) in res if n == name})
        common = [pl for pl in preds if all((name, K, pl) in res for K in ks)]
        avg = {}
        for K in ks:
            if common:
                avg[K] = (sum(res[(name, K, pl)][0] for pl in common) / len(common),
                          sum(res[(name, K, pl)][1] for pl in common) / len(common))
        best = min(avg, key=lambda K: avg[K][0]) if avg else None
        basis = "+".join(map(str, common)) if common else "-"
        for K in ks:
            per = [f"{res[(name, K, pl)][0]:.4f}" if (name, K, pl) in res else "" for pl in preds]
            a = avg.get(K)
            rows.append([name, seq_len, K] + per +
                        [f"{a[0]:.4f}" if a else "", f"{a[1]:.4f}" if a else "", basis, "*" if K == best else ""])
            lines.append(f"  {name:8s} K={K}  " + "  ".join(f"{pl}:{v or '-':>6s}" for pl, v in zip(preds, per)) +
                         (f"  | 평균({basis})={a[0]:.4f}" if a else "") + ("  <- best" if K == best else ""))
    tmp = out_path.with_name(out_path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "seq_len", "K"] + [f"mse_{pl}" for pl in preds] +
                   ["avg_mse", "avg_mae", "avg_over_pred_lens", "best"])
        w.writerows(rows)
    os.replace(tmp, out_path)                  # 두 GPU 실행이 동시에 써도 깨지지 않게
    if verbose:
        print("\n===== K 탐색 요약 (MSE) =====")
        print("\n".join(lines))
        print(f"요약 파일: {out_path}")


def mode_name(args):
    """결과 폴더·실행 이름: 예) bw_softmax (기존), bw_free_step, bw_free_two_stage_init1-1-0-0"""
    name = f"bw_{args.branch_weight}"
    if args.alternate != "none":
        name += f"_{args.alternate}"
    if args.branch_weight in ("free", "nonneg") and args.branch_weight_init.strip() not in ("", "1"):
        name += "_init" + args.branch_weight_init.replace(",", "-").replace(" ", "")
    return name


def parse_list(text, key):
    """로그에서 마지막 'key = [a, b, ...]' 줄을 읽어 float 리스트로."""
    m = re.findall(key + r" = \[([^\]]*)\]", text)
    return [float(v) for v in m[-1].split(",")] if m else None


BW_MAX_K = 5


def record_branch_stats(text, bw_csv, base):
    """학습된 가중치·기여도·체크포인트 경로를 branch_weights.csv 에 한 줄 추가하고 화면에 출력."""
    w, nrm, sh = parse_list(text, "branch_weight"), parse_list(text, "branch_norm"), parse_list(text, "branch_share")
    ck = re.findall(r"checkpoint_path = (.+)", text)
    ckpt = ck[-1].strip() if ck else ""
    pad = lambda xs: [f"{v:.4f}" for v in (xs or [])] + [""] * (BW_MAX_K - len(xs or []))
    if not bw_csv.exists():
        with open(bw_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(RESULT_HEADER + [f"w_{k}" for k in range(1, BW_MAX_K + 1)]
                                   + [f"norm_{k}" for k in range(1, BW_MAX_K + 1)]
                                   + [f"share_{k}(%)" for k in range(1, BW_MAX_K + 1)] + ["checkpoint"])
    with open(bw_csv, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(base + pad(w) + pad(nrm) + pad(sh) + [ckpt])
    if w:
        msg = "       branch 가중치 w = " + ", ".join(f"{v:.3f}" for v in w)
        if sh:
            msg += " | 기여 비율 = " + ", ".join(f"{v:.1f}%" for v in sh)
        print(msg)


def _mean_std(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, (sum((x - m) ** 2 for x in xs) / n) ** 0.5


def summarize_weights(mode_dir, seeds):
    """시드별 branch_weights.csv 를 모아 데이터셋·K·예측길이별 평균±표준편차 → weight_summary.csv"""
    rows = {}                                   # (dataset, K, pl) -> [ {w, share, mse}, ... ]
    for seed in seeds:
        f = mode_dir / f"seed_{seed}" / "branch_weights.csv"
        if not f.exists():
            continue
        with open(f, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                K = int(r["K"])
                rows.setdefault((r["dataset"], K, int(r["pred_len"])), []).append(dict(
                    seed=seed, mse=float(r["mse"]),
                    w=[float(r[f"w_{k}"]) for k in range(1, K + 1)],
                    share=[float(r[f"share_{k}(%)"]) for k in range(1, K + 1)] if r["share_1(%)"] else None,
                    ckpt=r.get("checkpoint", "")))
    if not rows:
        print(f"[정보] 아직 요약할 결과가 없습니다: {mode_dir}")
        return
    # 같은 (dataset, K, pl, seed) 가 여러 번 있으면(재실행) 마지막 것만
    for key in rows:
        rows[key] = list({r["seed"]: r for r in rows[key]}.values())
    # 데이터셋 대표값(avg): 예측길이별 값을 모두 모아서
    by_ds = {}
    for (ds, K, pl), rs in rows.items():
        by_ds.setdefault((ds, K), []).extend(rs)

    def line(ds, K, pl, rs):
        out = [ds, K, pl, len({r["seed"] for r in rs}), len(rs)]
        m, sd = _mean_std([r["mse"] for r in rs]); out += [f"{m:.4f}", f"{sd:.4f}"]
        for k in range(BW_MAX_K):
            if k < K:
                m, sd = _mean_std([r["w"][k] for r in rs]); out += [f"{m:.4f}", f"{sd:.4f}"]
            else:
                out += ["", ""]
        for k in range(BW_MAX_K):
            shs = [r["share"][k] for r in rs if r["share"] and k < K]
            if shs:
                m, sd = _mean_std(shs); out += [f"{m:.2f}", f"{sd:.2f}"]
            else:
                out += ["", ""]
        return out

    order = list(DATASETS)
    keys = sorted(rows, key=lambda x: (order.index(x[0]) if x[0] in order else 99, x[1], x[2]))
    out_rows, shown = [], set()
    for ds, K, pl in keys:
        out_rows.append(line(ds, K, pl, rows[(ds, K, pl)]))
        last_of_ds = all(k[:2] != (ds, K) or k[2] <= pl for k in keys)
        if last_of_ds and (ds, K) not in shown:
            out_rows.append(line(ds, K, "avg", by_ds[(ds, K)]))
            shown.add((ds, K))
    header = (["dataset", "K", "pred_len", "n_seeds", "n_runs", "mse_mean", "mse_std"]
              + [x for k in range(1, BW_MAX_K + 1) for x in (f"w_{k}_mean", f"w_{k}_std")]
              + [x for k in range(1, BW_MAX_K + 1) for x in (f"share_{k}_mean(%)", f"share_{k}_std")])
    out = mode_dir / "weight_summary.csv"
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")    # GPU 2개로 동시에 돌려도 파일이 깨지지 않게
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(out_rows)
    os.replace(tmp, out)
    print("\n===== 데이터셋별 branch 가중치 (시드 평균, 예측길이 전체) =====")
    for r in out_rows:
        if r[2] == "avg":
            K = r[1]
            ws = ", ".join(f"{r[7 + 2 * k]}±{r[8 + 2 * k]}" for k in range(K))
            print(f"  {r[0]:8s} K={K}  w = [{ws}]  (시드 {r[3]}개, MSE {r[5]}±{r[6]})")
    print(f"요약 파일: {out}")
    write_best_weights_json(mode_dir, rows, by_ds, seeds)


def write_best_weights_json(mode_dir, rows, by_ds, seeds):
    """LoRA 단계에서 불러 쓸 데이터셋별 최적 가중치 → best_branch_weights.json"""
    def ms(vals):
        return [round(_mean_std([v[k] for v in vals])[i], 6) for i in (0, 1) for k in range(len(vals[0]))]

    def wstat(rs):
        K = len(rs[0]["w"])
        m = ms([r["w"] for r in rs])
        shs = [r["share"] for r in rs if r["share"]]
        return {"weights_mean": m[:K], "weights_std": m[K:],
                "logits_for_init": [round(math.log(v), 6) for v in m[:K]] if min(m[:K]) > 0 else None,
                "share_mean(%)": ms(shs)[:K] if shs else None,
                "mse_mean": round(_mean_std([r["mse"] for r in rs])[0], 6),
                "n_runs": len(rs)}

    order = list(DATASETS)
    data = {}
    for (ds, K), rs in sorted(by_ds.items(), key=lambda x: (order.index(x[0][0]) if x[0][0] in order else 99, x[0][1])):
        entry = {"K": K, **wstat(rs), "per_pred_len": {}}
        for (d2, K2, pl), prs in sorted(rows.items(), key=lambda x: x[0][2]):
            if (d2, K2) != (ds, K):
                continue
            best = min(prs, key=lambda r: r["mse"])
            entry["per_pred_len"][str(pl)] = {**wstat(prs), "best_seed": best["seed"], "best_mse": best["mse"],
                                              "best_weights": [round(v, 6) for v in best["w"]],
                                              "best_checkpoint": best["ckpt"]}
        data[ds] = entry
    # 새 도메인용: 데이터셋 평균 w̄ (K 가 같은 데이터셋끼리)
    mean_over = {}
    for K in sorted({e["K"] for e in data.values()}):
        ws = [e["weights_mean"] for e in data.values() if e["K"] == K]
        m = [sum(w[k] for w in ws) / len(ws) for k in range(K)]
        mean_over[str(K)] = {"datasets": [d for d, e in data.items() if e["K"] == K],
                             "weights": [round(v, 6) for v in m],
                             "logits_for_init": [round(math.log(v), 6) for v in m] if min(m) > 0 else None}
    out = {"branch_weight_mode": mode_dir.name, "seeds": seeds,
           "note": "weights_mean: 시드·예측길이 평균 (softmax 모드면 합 1). logits_for_init = log(w) → softmax 하면 w.",
           "datasets": data, "mean_over_datasets": mean_over}
    path = mode_dir / "best_branch_weights.json"
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    for K, v in mean_over.items():
        print(f"  데이터셋 평균 w̄ (K={K}, {len(v['datasets'])}개) = {v['weights']}")
    print(f"최적 가중치 파일: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", default=None, help="dataset 폴더 경로(미지정 시 자동 탐색)")
    ap.add_argument("--datasets", default="ETTh1,ETTh2,ETTm1,ETTm2",
                    help="쉼표구분, 이 순서대로 실행 (기본: ETTh1, ETTh2, ETTm1, ETTm2, ECL)")
    ap.add_argument("--pred_lens", default="24,48,96,192", help="쉼표구분")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--itr", type=int, default=1, help="반복 실행(논문=3)")
    ap.add_argument("--python", default=sys.executable, help="사용할 파이썬(기본: 현재 파이썬)")
    ap.add_argument("--dry_run", action="store_true", help="실행하지 않고 명령만 출력")
    ap.add_argument("--ks", required=True, help="K (예: 3). 쉼표로 여러 개 가능. 'default' 면 데이터셋별 기본 K")
    ap.add_argument("--seq_len", type=int, default=512, help="입력 길이(논문=96, 이 실험=512)")
    ap.add_argument("--patch_size", type=int, default=16, help="첫 브랜치 patch size(논문=16)")
    ap.add_argument("--stride", type=int, default=None, help="첫 브랜치 stride(기본 patch_size/2, 논문 P=2S)")
    ap.add_argument("--fresh", action="store_true", help="이어하기 없이 처음부터(기존 결과는 백업)")
    ap.add_argument("--gpu", type=int, default=None, help="사용할 GPU 번호(0, 1, ...). 미지정 시 0번")
    ap.add_argument("--seeds",default="42,30,2021,2026,500",help="실험할 시드 목록(쉼표구분)",    )
    ap.add_argument("--branch_weight", default="nonneg", choices=["none", "softmax", "free", "nonneg"],
                    help="branch 가중합 방식: nonneg(w 직접, w≥0) / free(w 직접, 제약 없음) / softmax(합 1) / none(원본)")
    ap.add_argument("--branch_weight_lr", type=float, default=0.01, help="branch 가중치 전용 학습률")
    ap.add_argument("--alternate", default="step", choices=["none", "step", "epoch", "two_stage"],
                    help="w·Θ 업데이트 방식: none(동시) / step(배치마다 w→Θ) / epoch(번갈아) / two_stage(Θ 먼저→w)")
    ap.add_argument("--branch_weight_init", nargs="+", default=["k2"],
                    help="w 초기값 (free·nonneg 모드). 쉼표나 띄어쓰기 모두 가능: "
                         "k2 (앞 두 branch 1, 나머지 0) / 1 (모두 1) / 1,1,0.01,0.01 / 1 1 0.01 0.01")
    ap.add_argument("--stage1_epochs", type=int, default=0, help="two_stage 1단계(Θ) 최대 epoch (0=절반)")
    ap.add_argument("--summary_only", action="store_true", help="학습 없이 weight_summary.csv 만 다시 생성")
    args = ap.parse_args()
    # 초기값: "1 1 0 0" 또는 "1,1,0,0" 모두 → "1,1,0,0" 으로 통일
    args.branch_weight_init = ",".join(v for part in args.branch_weight_init for v in part.replace(",", " ").split())

    # 가중합 모델 파일이 있는지 확인
    hm = HERE / "models" / "HMformer_v3_weight.py"
    if not hm.exists() or "project_branch_weights" not in hm.read_text(encoding="utf-8"):
        sys.exit(f"[오류] {hm} 가 없거나 예전 버전입니다. models 폴더에 HMformer_v3_weight.py 를 넣은 뒤 다시 실행하세요.")

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not args.summary_only:
        for seed in seeds:
            run_for_seed(args, seed)
    if not args.dry_run:
        summarize_weights(HERE / "weight_results" / mode_name(args), seeds)

def run_for_seed(args, seed):
    if not MAIN.exists():
        sys.exit(f"[오류] main.py 를 못 찾음: {MAIN}  (이 스크립트는 Long-term_Forecasting 폴더에 있어야 합니다)")

    ds_dir = find_dataset_dir(args.dataset_dir)
    print(f"[정보] python      = {args.python}")
    print(f"[정보] dataset_dir = {ds_dir}")
    print(f"[정보] GPU         = {args.gpu if args.gpu is not None else '0 (기본)'}")
    prepare_solar(ds_dir)

    sel_ds = [d.strip() for d in args.datasets.split(",") if d.strip()]
    preds = [int(x) for x in args.pred_lens.split(",") if x.strip()]
    ks = None if args.ks.strip().lower() == "default" else [int(x) for x in args.ks.split(",") if x.strip()]
    stride = args.stride or args.patch_size // 2
    sweep = ks is not None
    print(f"[정보] seq_len={args.seq_len}, patch_size={args.patch_size}, stride={stride}, "
          f"K={'데이터셋별 기본값' if not sweep else ks}")
    print(f"[정보] 실행 순서: 예측길이 {preds} 각각에 대해 → 데이터셋 {sel_ds} → K")

    # log_dir = HERE / "logs_reproduce"
    # result_csv = HERE / "reproduce_results.csv"
    # summary_csv = HERE / "k_sweep_summary.csv"

    seed_dir = HERE / "weight_results" / mode_name(args) / f"seed_{seed}"
    print(f"[정보] branch_weight = {args.branch_weight} (가중치 학습률 {args.branch_weight_lr}), "
          f"alternate = {args.alternate}, w 초기값 = {args.branch_weight_init}, seed = {seed}")
    print(f"[정보] 결과 폴더 = {seed_dir}")
    if not args.dry_run:
        seed_dir.mkdir(parents=True, exist_ok=True)

    log_dir = seed_dir / "logs_reproduce"
    result_csv = seed_dir / "reproduce_results.csv"
    summary_csv = seed_dir / "k_sweep_summary.csv"
    bw_csv = seed_dir / "branch_weights.csv"

    if args.fresh and not args.dry_run and result_csv.exists():
        backup(result_csv)
    done = {} if args.fresh else load_done(result_csv)
    if done:
        print(f"[정보] 이어하기: 기존 결과 {len(done)}개 발견 → 성공한 실행은 건너뜀")
    if not args.dry_run:
        log_dir.mkdir(exist_ok=True)
        if not result_csv.exists():
            with open(result_csv, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(RESULT_HEADER)

    # 1) 데이터셋 정보 정리
    plan, skipped = [], []
    for name in sel_ds:
        if name not in DATASETS:
            print(f"[경고] 알 수 없는 데이터셋 건너뜀: {name}  (가능: {', '.join(DATASETS)})")
            skipped.append(name)
            continue
        cfg = DATASETS[name]
        csv_path = resolve_csv(ds_dir, cfg["csv_names"])
        if csv_path is None:
            print(f"[경고] {name}: CSV 없음({cfg['csv_names']}) → 건너뜀")
            skipped.append(name)
            continue
        cols = header_cols(csv_path)
        if cfg["is_ett"]:
            enc_in, target = 7, "OT"
        else:
            if "date" not in cols:
                print(f"[경고] {name}: {csv_path.name} 에 'date' 열이 없음 → 건너뜀")
                skipped.append(name)
                continue
            enc_in = len(cols) - 1                      # date 제외
            target = "OT" if "OT" in cols else cols[-1]  # OT 없으면 마지막 열
        k_list = []
        for K in (ks if sweep else [cfg["K"]]):
            err = check_k(args.seq_len, args.patch_size, stride, K)
            if err:
                print(f"[경고] {name} K={K}: seq_len={args.seq_len} 에서 불가능 ({err}) → 건너뜀")
            else:
                k_list.append(K)
        rows = split_rows(cfg, csv_path) if not args.dry_run else None
        print(f"[정보] {name}: csv={csv_path.name}, enc_in={enc_in}, target={target}, K={k_list}")
        plan.append(dict(name=name, cfg=cfg, csv_path=csv_path, enc_in=enc_in, target=target, ks=k_list, rows=rows))
    ks_by_ds = {d["name"]: d["ks"] for d in plan}

    # 2) 실행 순서: 예측길이 → 데이터셋 → K  (예: 96 으로 전 데이터셋 K=2~5 → 192 로 전 데이터셋 ...)
    jobs = [(pl, d, K) for pl in preds for d in plan for K in d["ks"]]
    todo = {}
    if not args.dry_run:
        for pl, d, K in jobs:
            if (d["name"], args.seq_len, K, pl) not in done:
                todo[(d["name"], K, pl)] = run_weight(d["cfg"], d["rows"], d["enc_in"], args.seq_len, pl)
        print(f"[정보] 이번에 실행할 학습: {len(todo)}개 (전체 {len(jobs)}개 중)")
    eta = ETA(todo)
    n_total = len(todo)
    n_skip_done = 0

    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)   # main.py 의 cuda:0 이 이 GPU 를 가리킴

    cur_pl = None
    for pl, d, K in jobs:
        name, cfg = d["name"], d["cfg"]
        if pl != cur_pl:
            cur_pl = pl
            print(f"\n===== 예측길이 {pl} =====")
        if sweep or args.seq_len != 96 or args.patch_size != 16:
            tag = f"{name}_K{K}_sl{args.seq_len}_p{args.patch_size}_{pl}"
        else:
            tag = f"{name}_{pl}"
        tag = f"{tag}_{mode_name(args)}_seed{seed}"
        log_file = log_dir / f"{tag}.log"
        if (name, args.seq_len, K, pl) in done:
            n_skip_done += 1
            print(f"    {tag}: 이미 완료(MSE={done[(name, args.seq_len, K, pl)][0]:.4f}) → 건너뜀")
            continue
        cmd = [
            args.python, "-u", str(MAIN),
            "--seed",str(seed),
            "--model", "HMformer", "--model_id", tag,
            "--data", cfg["data"],
            "--root_path", str(ds_dir) + os.sep,
            "--data_path", d["csv_path"].name,
            "--features", "M", "--target", d["target"],
            "--freq", "0", "--percent", "100",
            "--seq_len", str(args.seq_len), "--label_len", "48", "--pred_len", str(pl),
            "--enc_in", str(d["enc_in"]), "--c_out", str(d["enc_in"]),
            "--d_model", str(cfg["dm"]), "--d_ff", str(cfg["dff"]),
            "--n_heads", str(cfg["nh"]), "--e_layers", "3",
            "--patch_size", str(args.patch_size), "--stride", str(stride), "--fusion", str(K),
            "--dropout", "0.2", "--learning_rate", "0.0001",
            "--batch_size", str(cfg["bs"]),
            "--train_epochs", str(args.epochs), "--patience", "3",
            "--num_workers", "0", "--itr", str(args.itr),
            "--branch_weight", args.branch_weight, "--branch_weight_lr", str(args.branch_weight_lr),
            "--alternate", args.alternate, "--branch_weight_init", args.branch_weight_init,
            "--stage1_epochs", str(args.stage1_epochs),
        ]
        if args.dry_run:
            print("    " + " ".join(cmd[1:]))
            continue
        print(f">>> {tag} 실행 중... (K={K})  [{time.strftime('%m/%d %H:%M')} 시작]")
        t0 = time.time()
        with open(log_file, "w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.run(cmd, cwd=str(HERE), env=env,
                                  stdout=lf, stderr=subprocess.STDOUT)
        elapsed = time.time() - t0
        text = log_file.read_text(encoding="utf-8", errors="replace")
        mse = re.search(r"mse_mean = ([0-9.]+)", text)
        mae = re.search(r"mae_mean = ([0-9.]+)", text)
        if proc.returncode == 0 and mse and mae:
            mse_v, mae_v = mse.group(1), mae.group(1)
            print(f"    -> MSE={mse_v}  MAE={mae_v}")
        else:
            mse_v = mae_v = "FAILED"
            print(f"    -> 실패(exit={proc.returncode}). 로그 확인: {log_file}")
        with open(result_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([name, args.seq_len, K, pl, mse_v, mae_v])
        if mse_v != "FAILED":
            record_branch_stats(text, bw_csv, [name, args.seq_len, K, pl, mse_v, mae_v])
        if sweep:   # 중간에 끊겨도 요약이 남도록 매번 갱신 (다른 GPU 결과도 포함)
            write_k_summary(result_csv, ks_by_ds, preds, args.seq_len, summary_csv, verbose=False)
        eta.done((name, K, pl), elapsed)
        n_done = n_total - len(eta.todo)
        msg = f"       이번 {fmt_dur(elapsed)} | 진행 {n_done}/{n_total}"
        rem = eta.remaining()
        if eta.todo and rem is not None:
            end = time.strftime('%m/%d %H:%M', time.localtime(time.time() + rem))
            msg += f" | 남은 예상 약 {fmt_dur(rem)} → {end} 종료 예상"
        print(msg)

    if skipped:
        print(f"\n[정보] 건너뛴 데이터셋: {', '.join(skipped)}")
    if n_skip_done:
        print(f"[정보] 이미 완료돼서 건너뛴 실행: {n_skip_done}개")
    if sweep and not args.dry_run:
        write_k_summary(result_csv, ks_by_ds, preds, args.seq_len, summary_csv)

    if not args.dry_run:
        print(f"\n완료. 결과: {result_csv}")
        print(f"      로그: {log_dir}")


if __name__ == "__main__":
    main()
