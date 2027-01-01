import argparse
import collections
import csv
import glob
import hashlib
import json
import math
import os
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.signal import fftconvolve
from scipy.special import expit, ndtri
from scipy.stats import norm, rankdata
from sklearn.model_selection import StratifiedKFold
from torch import nn

EDA_NUMERIC_AND_BOOL_COLS = [
    "age",
    "job_level",
    "monthly_income",
    "stock_option_level",
    "salary_hike_pct",
    "years_at_company",
    "total_working_years",
    "years_since_promotion",
    "num_prior_companies",
    "commute_minutes",
    "overtime_hours_per_week",
    "business_travel_days_per_year",
    "training_hours",
    "manager_support_score",
    "burnout_score",
    "engagement_score",
    "work_life_balance_score",
    "performance_rating",
    "last_review_score",
    "perceived_ai_job_risk",
    "uses_ai_tools_at_work",
]

OWN_37_MODELS = [
    "lgb_raw_b5",
    "lgb_te_b5",
    "lgb_res_b5",
    "xgb_hist_te_b5",
    "cb_x10_te_b5",
    "X12_LinTE_b5",
    "x18_cat_from_glm_b5",
    "x23_glmstart_nocounts_b5f10",
    "x24_xgb_counts_b5",
    "x25_glmstart_12pairs_b5f10",
    "x26_cat_from_start_b5f10",
    "x27_linear_from_start_b5f10",
    "x28_mlp_from_start_b5f10",
    "x33_hierarchical_b5",
    "x35_tokens_from_start_b5",
    "x36_aode_glmstart_b5",
    "x38_tabm_ple",
    "x30_gentf",
    "x31_gentf_ft",
    "x34_gentf_order8",
    "x40_gentf_regularised",
    "x46_gentf_random",
    "x55_gentf_4seeds",
    "x50_field_evidence",
    "x51_mlp_evidence",
    "x53_evidence_poly2",
    "x56_mlp_evidence4_b5",
    "x57_gentf_delta",
    "x60_mlp_evidence2_b5",
    "x61_gentf_fixed_orders",
    "x63_gentf_split",
    "x67_mlp_evidence_split_b5",
    "x68_evidence_poly2_split",
    "x69_trees_evidence_split_b5",
    "x63_gentf_split_s2002",
    "x71_gpt2_fixed_order",
    "x71_gpt2_fixed_order_s2002",
]

PUBLIC_DROP_PATTERN = (
    r"^amanatar|^subodhdahal|^next2060judge|fo10|fieldllr|10f|hierboost|hierglm"
)

X602_EXTRA_PUBLIC = {
    "nb": ("oof-judge", "base_oof.csv", "gentf_fixed_bag4", "base_test.csv", "gentf_fixed_bag4"),
    "g3": ("oof-judge", "gpt2_own_oof.csv", "gpt2_llr", "gpt2_own_test.csv", "gpt2_llr"),
    "b21": ("series-artifacts", "gtf_big_s21_oof.npy", None, "gtf_big_s21_test.npy", None),
    "b22": ("series-artifacts", "gtf_big_s22_oof.npy", None, "gtf_big_s22_test.npy", None),
    "e11": ("series-artifacts", "gtf_e20_s11_oof.npy", None, "gtf_e20_s11_test.npy", None),
    "e12": ("series-artifacts", "gtf_e20_s12_oof.npy", None, "gtf_e20_s12_test.npy", None),
    "e13": ("series-artifacts", "gtf_e20_s13_oof.npy", None, "gtf_e20_s13_test.npy", None),
    "e14": ("series-artifacts", "gtf_e20_s14_oof.npy", None, "gtf_e20_s14_test.npy", None),
    "hal": ("", "oof_narwhal.csv", "halnet", "test_members.csv", "halnet"),
    "halg": ("", "oof_narwhal.csv", "halnet_g", "test_members.csv", "halnet_g"),
}

X602_GRID = [(1.0, 0.01), (1.0, 0.001), (0.4, 0.01), (0.4, 0.001)]

SUPER_BLEND_WEIGHTS = {
    "x602": 0.35,
    "p11_own": 0.30,
    "x470_raw": 0.15,
    "s9009_raw": 0.10,
    "x444_raw": 0.10,
}

LM_CONFIG = {
    "ep_orig": 60,
    "lr_orig": 5e-5,
    "bs_orig": 16,
    "epochs": 5,
    "lr": 7e-5,
    "batch": 64,
    "warmup": 300,
    "infer_batch": 512,
    "pad_multiple": 4,
}


def make_folds(y, n_splits=5, seed=42):
    fold = np.empty(len(y), dtype=np.int64)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for f, (_, val_idx) in enumerate(splitter.split(y, y)):
        fold[val_idx] = f
    return fold


def probit_scores(values):
    arr = np.asarray(values, dtype=np.float64)
    return ndtri((rankdata(arr) - 0.5) / len(arr))


def norm_by_fold(values, fold_indices):
    out = np.empty(len(values), dtype=np.float64)
    for idx in fold_indices:
        out[idx] = probit_scores(values[idx])
    return out


def roc_auc_score_fast(y, scores):
    pos = scores[y == 1]
    neg = scores[y == 0]
    m, n = len(pos), len(neg)
    ranks = rankdata(np.r_[pos, neg])
    return float(((ranks[:m] - rankdata(pos)) / n).mean())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_file(root, filename, part=""):
    hits = sorted(
        p for p in glob.glob(f"{root}/**/{filename}", recursive=True) if part in p
    )
    if not hits:
        raise FileNotFoundError(f"Missing required input: {part} {filename}")
    return hits[0]


def read_prediction_column(path, col, ids):
    if path.endswith(".npy"):
        arr = np.load(path, allow_pickle=False)
        arr = arr if arr.ndim == 1 else arr.reshape(len(arr), -1)[:, 0]
    elif path.endswith(".npz"):
        data = np.load(path, allow_pickle=False)
        key = col if col in data else list(data.keys())[0]
        arr = data[key]
        arr = arr if arr.ndim == 1 else arr.reshape(len(arr), -1)[:, 0]
    else:
        df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
        if "id" in df.columns:
            if not df["id"].is_unique:
                raise ValueError(f"Duplicate id values in {path}")
            df = df.set_index("id").loc[ids]
        arr = df[col].to_numpy()
    arr = np.asarray(arr, dtype=np.float64)
    if len(arr) != len(ids):
        raise ValueError(f"Expected {len(ids)} rows in {path}, got {len(arr)}")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values in {path}")
    return arr


class TabularTextEncoder:
    def __init__(self, X, num_cols, cat_cols, col_names, cat_levels, orig_df, encode, eos):
        self.decimal = {
            j: bool(np.any(np.abs(X[:, j] - np.round(X[:, j])) > 1e-6)) for j in num_cols
        }
        self.levels = cat_levels
        self.encode = encode
        self.head_offset = 1_000_000

        cols = [["No", "Yes"]] + [self.format_col(X[:, j], j) for j in range(X.shape[1])]
        if orig_df is not None:
            cols = [
                sorted(set(c) | set(self.clean_orig_col(orig_df[name], j - 1)))
                for j, (c, name) in enumerate(zip(cols, ["attrition"] + col_names))
            ]

        digits = {
            t
            for v in range(1000)
            for s in (str(v), f" {v}", f".{v}")
            for t in encode(s)
        }
        value_tokens = {t for c in cols for v in set(c) for t in encode(" " + v)}
        head_tokens = {self.head_offset + j for j in range(len(cols))}
        self.vocab = sorted(digits | {eos} | head_tokens | value_tokens)
        self.token_to_idx = {t: i for i, t in enumerate(self.vocab)}
        self.eos = self.token_to_idx[eos]
        self.known = [set(c) for c in cols]
        self.piece_map = {}
        self.rows = []

    def format_col(self, values, j):
        uniq = np.unique(values)
        if j in self.levels:
            lv = self.levels[j]
            return [
                lv[int(v)] if lv is not None and 0 <= int(v) < len(lv) else f"c{int(v)}"
                for v in uniq
            ]
        return [f"{v:.1f}" if self.decimal[j] else str(int(round(v))) for v in uniq]

    def clean_orig_col(self, series, j):
        if j < 0:
            return [{"1": "Yes", "0": "No"}.get(v, v) for v in series]
        if j in self.levels:
            return list(series)
        vals = pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy(float)
        return [f"{q:.1f}" if self.decimal[j] else str(int(round(q))) for q in vals]

    def index_words(self, col_idx, words):
        out = []
        for word in words:
            key = (col_idx, word)
            if key not in self.piece_map:
                toks = self.encode(" " + word)
                if any(t not in self.token_to_idx for t in toks):
                    toks = self.encode(" " + sorted(self.known[col_idx])[0])
                self.piece_map[key] = len(self.rows)
                self.rows.append(
                    [self.token_to_idx[self.head_offset + col_idx]]
                    + [self.token_to_idx[t] for t in toks]
                )
            out.append(self.piece_map[key])
        return np.array(out, dtype=np.int64)

    def encode_matrix(self, X, y=None):
        codes = np.empty((len(X), X.shape[1] + 1), dtype=np.int64)
        yes_no = self.index_words(0, ["No", "Yes"])
        codes[:, 0] = yes_no[np.asarray(y, dtype=np.int64)] if y is not None else yes_no[0]
        for j in range(X.shape[1]):
            _, inv = np.unique(X[:, j], return_inverse=True)
            codes[:, j + 1] = self.index_words(j + 1, self.format_col(X[:, j], j))[
                inv.ravel()
            ]
        return codes

    def encode_orig_table(self, orig_df, col_names):
        return np.stack(
            [
                self.index_words(j, self.clean_orig_col(orig_df[name], j - 1))
                for j, name in enumerate(["attrition"] + col_names)
            ],
            axis=1,
        )

    def build_lookup_table(self, device):
        width = max(len(r) for r in self.rows)
        padded = [r + [-1] * (width - len(r)) for r in self.rows]
        return torch.tensor(padded, dtype=torch.long, device=device)


class Float32LMHead(nn.Linear):
    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return F.linear(x.float(), self.weight.float())


def build_pruned_causal_lm(model_name, encoder, col_names, encode, device):
    from transformers import AutoTokenizer, GPT2LMHeadModel

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    net = GPT2LMHeadModel.from_pretrained(model_name, attn_implementation="sdpa")
    base_emb = net.transformer.wte.weight.data.clone()

    all_names = ["attrition"] + col_names
    emb_rows = []
    for tok_id in encoder.vocab:
        if tok_id < encoder.head_offset:
            emb_rows.append(base_emb[tok_id])
        else:
            col_text = ", " + all_names[tok_id - encoder.head_offset].replace("_", " ") + " is"
            col_toks = torch.tensor(encode(col_text), dtype=torch.long)
            emb_rows.append(base_emb[col_toks].mean(dim=0))

    pruned_emb = torch.stack(emb_rows).clone()
    net.config.vocab_size = len(pruned_emb)
    net.config.use_cache = False
    net.transformer.wte = nn.Embedding(*pruned_emb.shape)
    net.lm_head = Float32LMHead(pruned_emb.shape[1], len(pruned_emb), bias=False)
    net.transformer.wte.weight.data.copy_(pruned_emb)
    net.lm_head.weight = net.transformer.wte.weight
    for block in net.transformer.h:
        block.mlp.act = nn.GELU(approximate="tanh")
    return net.to(device), tokenizer.eos_token_id


def pack_token_sequences(lookup_table, codes, order, eos, pad_multiple=4):
    toks = lookup_table[codes.gather(1, order)]
    valid = toks >= 0
    n, k, _ = toks.shape
    positions = valid.view(n, -1).long().cumsum(1).view_as(valid) - 1
    lengths = valid.view(n, -1).sum(1)
    seq_len = -(-(int(lengths.max()) + 1) // pad_multiple) * pad_multiple
    r, c, p = valid.nonzero(as_tuple=True)
    input_ids = torch.full((n, seq_len), eos, dtype=torch.long, device=toks.device)
    slot_ids = torch.full((n, seq_len), k, dtype=torch.long, device=toks.device)
    input_ids[r, positions[r, c, p]] = toks[r, c, p]
    slot_ids[r, positions[r, c, p]] = order[r, c]
    mask = torch.arange(seq_len, device=toks.device)[None] <= lengths[:, None]
    return input_ids, slot_ids, mask


def token_log_probs(net, input_ids, device, plain=False):
    use_bf16 = device.type == "cpu" or torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    amp_enabled = device.type == "cuda" and (net.training or not use_bf16)
    with torch.autocast(device.type, amp_dtype, enabled=amp_enabled):
        logits = (net.forward if plain else net)(input_ids=input_ids).logits[:, :-1]
    loss = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        input_ids[:, 1:].reshape(-1),
        reduction="none",
    )
    return -loss.view(len(input_ids), -1)


def fit_causal_lm_stage(net, lookup_table, codes, eos, order, batch_size, lr, epochs, seed, device):
    gen = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(
        net.parameters(), lr=lr, weight_decay=0.0, fused=(device.type == "cuda")
    )
    use_scaler = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    steps_per_epoch = len(codes) // batch_size
    total_steps = steps_per_epoch * epochs
    warmup = LM_CONFIG["warmup"]
    step = 0
    net.train()

    for _ in range(epochs):
        perm = torch.randperm(len(codes), device=device, generator=gen)
        for s in range(steps_per_epoch):
            batch_codes = codes[perm[s * batch_size : (s + 1) * batch_size]]
            if order is None:
                batch_order = torch.rand(batch_codes.shape, device=device, generator=gen).argsort(1)
            else:
                batch_order = order.expand(len(batch_codes), -1)
            lr_scale = min(
                (step + 1) / warmup,
                max(0.0, (total_steps - step) / max(1, total_steps - warmup)),
            )
            for group in opt.param_groups:
                group["lr"] = lr * lr_scale
            input_ids, _, mask = pack_token_sequences(
                lookup_table, batch_codes, batch_order, eos, LM_CONFIG["pad_multiple"]
            )
            target_mask = mask[:, 1:]
            loss = -(token_log_probs(net, input_ids, device) * target_mask).sum() / target_mask.sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1

    return net.eval()


def score_bayes_llr(net, lookup_table, codes, eos, order, class_tokens, device):
    batch_size = LM_CONFIG["infer_batch"]
    outputs = []
    with torch.no_grad():
        for start in range(0, len(codes), batch_size):
            chunk = codes[start : start + batch_size].clone()
            sums = []
            for cls_tok in (class_tokens[1], class_tokens[0]):
                chunk[:, 0] = cls_tok
                input_ids, slot_ids, mask = pack_token_sequences(
                    lookup_table, chunk, order.expand(len(chunk), -1), eos, LM_CONFIG["pad_multiple"]
                )
                lp = token_log_probs(net, input_ids, device, plain=True) * mask[:, 1:]
                col_sum = torch.zeros(len(chunk), codes.shape[1] + 1, device=device)
                col_sum.scatter_add_(1, slot_ids[:, 1:], lp)
                sums.append(col_sum)
            outputs.append((sums[0] - sums[1])[:, 1:].float().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def train_and_score_causal_lm(
    train_csv,
    test_csv,
    orig_csv,
    model_name,
    order_seed,
    fold_idx,
    out_npz,
):
    from transformers import AutoTokenizer

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    orig_df = pd.read_csv(orig_csv, dtype=str, keep_default_na=False) if orig_csv else None

    y_all = (train_df["attrition"] == "Yes").to_numpy(dtype=np.int64)
    folds = make_folds(y_all, n_splits=5, seed=42)
    feature_cols = [c for c in train_df.columns if c not in ("id", "attrition")]

    num_cols, cat_cols, cat_levels = [], [], {}
    X_tr_list, X_te_list = [], []
    for j, col in enumerate(feature_cols):
        if train_df[col].dtype == object or train_df[col].dtype == bool:
            levels = sorted(train_df[col].astype(str).unique())
            mapping = {v: i for i, v in enumerate(levels)}
            cat_cols.append(j)
            cat_levels[j] = levels
            X_tr_list.append(train_df[col].astype(str).map(mapping).to_numpy(dtype=np.float64))
            X_te_list.append(test_df[col].astype(str).map(mapping).to_numpy(dtype=np.float64))
        else:
            num_cols.append(j)
            X_tr_list.append(train_df[col].to_numpy(dtype=np.float64))
            X_te_list.append(test_df[col].to_numpy(dtype=np.float64))

    X_all = np.column_stack(X_tr_list)
    X_test = np.column_stack(X_te_list)

    if fold_idx == 9:
        tr_mask = np.ones(len(y_all), dtype=bool)
        va_mask = np.zeros(len(y_all), dtype=bool)
    else:
        tr_mask = folds != fold_idx
        va_mask = folds == fold_idx

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encode = lambda s: tokenizer(s, add_special_tokens=False).input_ids
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")

    encoder = TabularTextEncoder(
        X_all[tr_mask], num_cols, cat_cols, feature_cols, cat_levels, orig_df, encode, tokenizer.eos_token_id
    )
    train_codes = torch.from_numpy(encoder.encode_matrix(X_all[tr_mask], y_all[tr_mask])).to(device)
    test_codes = torch.from_numpy(encoder.encode_matrix(X_test)).to(device)
    val_codes = torch.from_numpy(encoder.encode_matrix(X_all[va_mask])).to(device) if va_mask.any() else None
    orig_codes = (
        torch.from_numpy(encoder.encode_orig_table(orig_df, feature_cols)).to(device)
        if orig_df is not None
        else None
    )
    class_tokens = [int(v) for v in encoder.index_words(0, ["No", "Yes"])]
    lookup_table = encoder.build_lookup_table(device)

    base_seed = int(order_seed) // 1000
    torch.manual_seed(base_seed)
    net, _ = build_pruned_causal_lm(model_name, encoder, feature_cols, encode, device)
    torch._dynamo.config.cache_size_limit = 64
    torch._dynamo.config.suppress_errors = True
    net.compile(dynamic=False)

    if orig_codes is not None:
        net = fit_causal_lm_stage(
            net,
            lookup_table,
            orig_codes,
            encoder.eos,
            None,
            LM_CONFIG["bs_orig"],
            LM_CONFIG["lr_orig"],
            LM_CONFIG["ep_orig"],
            base_seed,
            device,
        )

    perm = np.concatenate([[0], 1 + np.random.RandomState(100 + base_seed).permutation(X_all.shape[1])])
    order = torch.tensor(perm, dtype=torch.long, device=device)[None]
    net = fit_causal_lm_stage(
        net,
        lookup_table,
        train_codes,
        encoder.eos,
        order,
        LM_CONFIG["batch"],
        LM_CONFIG["lr"],
        LM_CONFIG["epochs"],
        int(order_seed),
        device,
    )

    prior_logit = float(np.log(y_all[tr_mask].mean() / (1.0 - y_all[tr_mask].mean())))
    test_fields = score_bayes_llr(net, lookup_table, test_codes, encoder.eos, order, class_tokens, device)
    test_probs = expit(test_fields.sum(axis=1, dtype=np.float64) + prior_logit)

    payload = {"test_ids": test_df["id"].to_numpy(), "test_pred": test_probs}
    if val_codes is not None:
        val_fields = score_bayes_llr(net, lookup_table, val_codes, encoder.eos, order, class_tokens, device)
        val_probs = expit(val_fields.sum(axis=1, dtype=np.float64) + prior_logit)
        payload["val_ids"] = train_df.loc[va_mask, "id"].to_numpy()
        payload["val_pred"] = val_probs
        payload["val_auc"] = np.array([roc_auc_score_fast(y_all[va_mask], val_probs)])

    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    np.savez_compressed(out_npz, **payload)


def fit_ridge_logistic_newton(Z, y, lam, max_iter=15, tol=1e-5, w_init=None):
    n, k = Z.shape
    w = np.zeros(k + 1, dtype=np.float64) if w_init is None else w_init.copy()
    if not w.any():
        m = float(y.mean())
        w[k] = np.log(m / (1.0 - m))
    Z32 = Z.astype(np.float32, copy=False)

    for _ in range(max_iter):
        logits = (Z32 @ w[:k].astype(np.float32)).astype(np.float64) + w[k]
        p = expit(logits)
        r = p - y
        s = p * (1.0 - p)
        grad = np.r_[Z32.T @ r.astype(np.float32) / n + lam * w[:k], r.mean()]
        S = Z32 * np.sqrt(s)[:, None].astype(np.float32)
        H = np.empty((k + 1, k + 1), dtype=np.float64)
        H[:k, :k] = (S.T @ S).astype(np.float64) / n + lam * np.eye(k)
        H[:k, k] = H[k, :k] = (Z32.T @ s.astype(np.float32)).astype(np.float64) / n
        H[k, k] = float(s.mean())
        step = np.linalg.solve(H + 1e-9 * np.eye(k + 1), grad)
        w -= step
        if np.abs(step).max() < tol:
            break
    return w


def run_p11_own_stack(input_root, out_dir, lam=1e-4):
    bank = np.load(find_file(input_root, "bank.npz"))
    order = np.argsort(bank["ids"])
    ids = bank["ids"][order]
    fold = bank["fold"][order]
    y = bank["y"][order].astype(np.float64)
    torder = np.argsort(bank["test_ids"])
    tids = bank["test_ids"][torder]
    fold_indices = [np.flatnonzero(fold == f) for f in range(5)]

    oof_cols, test_cols = [], []
    for name in OWN_37_MODELS:
        df_oof = pd.read_csv(find_file(input_root, f"{name}_oof.csv")).set_index("id").loc[ids]
        oof_raw = df_oof["p_yes"].to_numpy(dtype=np.float64)
        test_raw = read_prediction_column(find_file(input_root, f"{name}_test.csv"), "attrition", tids)
        oof_cols.append(norm_by_fold(oof_raw, fold_indices).astype(np.float32))
        test_cols.append(probit_scores(test_raw).astype(np.float32))

    Z = np.stack(oof_cols, axis=1)
    Zt = np.stack(test_cols, axis=1)
    oof_logits = np.empty(len(y), dtype=np.float64)

    for f in range(5):
        tr = fold != f
        w = fit_ridge_logistic_newton(Z[tr], y[tr], lam=lam)
        oof_logits[~tr] = Z[~tr] @ w[:-1] + w[-1]

    w_full = fit_ridge_logistic_newton(Z, y, lam=lam)
    test_logits = Zt @ w_full[:-1] + w_full[-1]

    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"id": ids, "fold": fold, "y": y.astype(int), "p_yes": expit(oof_logits)}).to_csv(
        os.path.join(out_dir, "p11_own_0.0001_oof.csv"), index=False
    )
    pd.DataFrame({"id": tids, "attrition": expit(test_logits)}).to_csv(
        os.path.join(out_dir, "p11_own_0.0001_test.csv"), index=False
    )
    return roc_auc_score_fast(y, oof_logits)


def pairwise_auc_grad_fft(scores, labels, tau, bins=4000):
    lo = float(scores.min())
    hi = float(scores.max()) + 1e-6
    h = (hi - lo) / (bins - 1)
    q = (scores - lo) / h
    idx = np.minimum(q.astype(np.int64), bins - 2)
    u = q - idx

    P = np.bincount(idx[labels], 1.0 - u[labels], bins) + np.bincount(idx[labels] + 1, u[labels], bins)
    N = np.bincount(idx[~labels], 1.0 - u[~labels], bins) + np.bincount(idx[~labels] + 1, u[~labels], bins)
    m, n = P.sum(), N.sum()

    d = np.arange(-(bins - 1), bins) * h / tau
    kernel_loss = np.logaddexp(0.0, -d)
    kernel_grad = -expit(-d) / tau

    conv = lambda x, k: fftconvolve(x, k)[bins - 1 : 2 * bins - 1]
    loss_pos = conv(N, kernel_loss)
    grad_pos = conv(N, kernel_grad)
    grad_neg = conv(P, -kernel_grad[::-1])

    loss_val = float(P @ loss_pos) / (m * n)
    row_grad = np.where(
        labels,
        grad_pos[idx] * (1.0 - u) + grad_pos[idx + 1] * u,
        grad_neg[idx] * (1.0 - u) + grad_neg[idx + 1] * u,
    ) / (m * n)
    return loss_val, row_grad


def fit_smooth_auc_lbfgs(Z, labels, w0, tau, lam):
    Z32 = Z.astype(np.float32, copy=False)
    scale = float((Z32 @ w0.astype(np.float32)).std())
    w_ref = w0 / scale

    def objective(w):
        s = (Z32 @ w.astype(np.float32)).astype(np.float64)
        loss, g = pairwise_auc_grad_fft(s, labels, tau)
        diff = w - w_ref
        total_loss = loss + 0.5 * lam * float(diff @ diff)
        total_grad = (Z32.T @ g.astype(np.float32)).astype(np.float64) + lam * diff
        return total_loss, total_grad

    res = minimize(
        objective,
        w_ref,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 40, "maxcor": 15},
    )
    return res.x


def run_x602_smooth_auc_stack(input_root, out_dir, ridge_init=1e-3):
    bank = np.load(find_file(input_root, "bank.npz"))
    order = np.argsort(bank["ids"])
    ids = bank["ids"][order]
    fold = bank["fold"][order]
    y = bank["y"][order].astype(np.float64)
    torder = np.argsort(bank["test_ids"])
    tids = bank["test_ids"][torder]
    fold_indices = [np.flatnonzero(fold == f) for f in range(5)]

    oof_cols, test_cols = [], []

    def add_column(oof_arr, test_arr):
        oof_cols.append(norm_by_fold(oof_arr, fold_indices).astype(np.float32))
        test_cols.append(probit_scores(test_arr).astype(np.float32))

    for name in OWN_37_MODELS + ["x270_bayes_pairs"]:
        df_oof = pd.read_csv(find_file(input_root, f"{name}_oof.csv")).set_index("id").loc[ids]
        add_column(
            df_oof["p_yes"].to_numpy(dtype=np.float64),
            read_prediction_column(find_file(input_root, f"{name}_test.csv"), "attrition", tids),
        )

    pub_names = bank["names"].tolist()
    keep_idx = [j for j, n in enumerate(pub_names) if not re.search(PUBLIC_DROP_PATTERN, n)]
    Bo = bank["oof"][order]
    Bt = bank["test"][torder]
    for j in keep_idx:
        add_column(Bo[:, j], Bt[:, j])
    del Bo, Bt

    for _, (part, f_oof, c_oof, f_test, c_test) in X602_EXTRA_PUBLIC.items():
        add_column(
            read_prediction_column(find_file(input_root, f_oof, part), c_oof, ids),
            read_prediction_column(find_file(input_root, f_test, part), c_test, tids),
        )

    Z = np.stack(oof_cols, axis=1)
    Zt = np.stack(test_cols, axis=1)
    outer = [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(5)]

    oof_by_cfg = {cfg: np.zeros(len(y), dtype=np.float64) for cfg in X602_GRID}
    test_by_cfg = {}

    for f in list(range(5)) + ["all"]:
        tr_rows = outer[f][0] if f != "all" else np.arange(len(y))
        Z_tr = Z[tr_rows]
        lab_tr = y[tr_rows].astype(bool)
        w0 = fit_ridge_logistic_newton(Z_tr, y[tr_rows], lam=ridge_init)[:-1]
        for cfg in X602_GRID:
            w = fit_smooth_auc_lbfgs(Z_tr, lab_tr, w0, cfg[0], cfg[1])
            if f == "all":
                test_by_cfg[cfg] = Zt @ w
            else:
                va_rows = outer[f][1]
                oof_by_cfg[cfg][va_rows] = probit_scores(Z[va_rows] @ w)

    mean_oof = sum(norm_by_fold(v, fold_indices) for v in oof_by_cfg.values())
    mean_test = sum(probit_scores(v) for v in test_by_cfg.values())
    mean_oof = norm_by_fold(mean_oof, fold_indices)
    mean_test = probit_scores(mean_test)

    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"id": ids, "fold": fold, "y": y.astype(int), "p_yes": expit(mean_oof)}).to_csv(
        os.path.join(out_dir, "x602_auc_all_mean_oof.csv"), index=False
    )
    pd.DataFrame({"id": tids, "attrition": expit(mean_test)}).to_csv(
        os.path.join(out_dir, "x602_auc_all_mean_test.csv"), index=False
    )
    return roc_auc_score_fast(y, mean_oof)


def load_component_average(paths, ids, col):
    preds = [probit_scores(read_prediction_column(p, col, ids)) for p in paths]
    return probit_scores(np.mean(preds, axis=0))


def build_x_final_super_01(
    test_ids_csv,
    x602_path,
    p11_own_path,
    x470_raw_paths,
    s9009_raw_paths,
    x444_raw_paths,
    out_csv,
):
    tids = pd.read_csv(test_ids_csv, usecols=["id"])["id"].to_numpy()
    if len(tids) != 299867:
        raise ValueError(f"Expected 299867 test rows, got {len(tids)}")

    z_x602 = probit_scores(read_prediction_column(x602_path, "attrition", tids))
    z_p11 = probit_scores(read_prediction_column(p11_own_path, "attrition", tids))
    z_x470 = load_component_average(x470_raw_paths, tids, "test_pred")
    z_s9009 = load_component_average(s9009_raw_paths, tids, "test_pred")
    z_x444 = load_component_average(x444_raw_paths, tids, "test_pred")

    score = (
        SUPER_BLEND_WEIGHTS["x602"] * z_x602
        + SUPER_BLEND_WEIGHTS["p11_own"] * z_p11
        + SUPER_BLEND_WEIGHTS["x470_raw"] * z_x470
        + SUPER_BLEND_WEIGHTS["s9009_raw"] * z_s9009
        + SUPER_BLEND_WEIGHTS["x444_raw"] * z_x444
    )
    pred = norm.cdf(score / float(np.std(score)))
    if not np.isfinite(pred).all():
        raise ValueError("Final predictions contain non-finite values")

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    pd.DataFrame({"id": tids, "attrition": pred}).to_csv(out_csv, index=False)

    summary = {
        "submission": "S-46",
        "name": "X-FINAL-SUPER-01",
        "rows": int(len(pred)),
        "weights": SUPER_BLEND_WEIGHTS,
        "min": round(float(pred.min()), 6),
        "mean": round(float(pred.mean()), 6),
        "max": round(float(pred.max()), 6),
        "sha256": sha256_file(out_csv),
    }
    print(json.dumps(summary, indent=2))
    return summary


def bin_score_interval(v):
    if v < 3.0:
        return "(-inf, 3.0)"
    if v < 5.0:
        return "[3.0, 5.0)"
    if v < 7.0:
        return "[5.0, 7.0)"
    if v < 8.5:
        return "[7.0, 8.5)"
    return "[8.5, +inf)"


def bin_overtime_interval(v):
    if v < 2.0:
        return "[0, 2)"
    if v < 5.0:
        return "[2, 5)"
    if v < 10.0:
        return "[5, 10)"
    if v < 15.0:
        return "[10, 15)"
    return "[15, +inf)"


def bin_income_interval(v):
    if v < 4000.0:
        return "(-inf, 4000)"
    if v < 7000.0:
        return "[4000, 7000)"
    if v < 11000.0:
        return "[7000, 11000)"
    return "[11000, +inf)"


def run_eda_report(train_csv, out_json):
    n = 0
    sy = 0
    sx = {c: 0.0 for c in EDA_NUMERIC_AND_BOOL_COLS}
    sx2 = {c: 0.0 for c in EDA_NUMERIC_AND_BOOL_COLS}
    sxy = {c: 0.0 for c in EDA_NUMERIC_AND_BOOL_COLS}
    groups = {
        "burnout_score": collections.defaultdict(lambda: [0, 0]),
        "engagement_score": collections.defaultdict(lambda: [0, 0]),
        "overtime_hours_per_week": collections.defaultdict(lambda: [0, 0]),
        "work_mode": collections.defaultdict(lambda: [0, 0]),
        "monthly_income": collections.defaultdict(lambda: [0, 0]),
        "uses_ai_tools_at_work": collections.defaultdict(lambda: [0, 0]),
    }
    seen_features = set()
    duplicate_feature_rows = 0

    with open(train_csv, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        feature_cols = [c for c in reader.fieldnames if c not in ("id", "attrition")]
        for row in reader:
            n += 1
            y = 1 if row["attrition"] == "Yes" else 0
            sy += y
            feat_key = tuple(row[c] for c in feature_cols)
            if feat_key in seen_features:
                duplicate_feature_rows += 1
            else:
                seen_features.add(feat_key)
            for c in EDA_NUMERIC_AND_BOOL_COLS:
                v = (1.0 if row[c] == "True" else 0.0) if c == "uses_ai_tools_at_work" else float(row[c])
                sx[c] += v
                sx2[c] += v * v
                sxy[c] += v * y
            bk = bin_score_interval(float(row["burnout_score"]))
            groups["burnout_score"][bk][0] += 1
            groups["burnout_score"][bk][1] += y
            ek = bin_score_interval(float(row["engagement_score"]))
            groups["engagement_score"][ek][0] += 1
            groups["engagement_score"][ek][1] += y
            ok = bin_overtime_interval(float(row["overtime_hours_per_week"]))
            groups["overtime_hours_per_week"][ok][0] += 1
            groups["overtime_hours_per_week"][ok][1] += y
            wk = row["work_mode"]
            groups["work_mode"][wk][0] += 1
            groups["work_mode"][wk][1] += y
            ik = bin_income_interval(float(row["monthly_income"]))
            groups["monthly_income"][ik][0] += 1
            groups["monthly_income"][ik][1] += y
            ak = row["uses_ai_tools_at_work"]
            groups["uses_ai_tools_at_work"][ak][0] += 1
            groups["uses_ai_tools_at_work"][ak][1] += y

    my = sy / n
    vy = my * (1.0 - my)
    correlations = []
    for c in EDA_NUMERIC_AND_BOOL_COLS:
        mx = sx[c] / n
        vx = max(sx2[c] / n - mx * mx, 0.0)
        cov = sxy[c] / n - mx * my
        r = cov / math.sqrt(vx * vy) if vx > 0.0 else 0.0
        correlations.append(
            {
                "feature": c,
                "r_point_biserial": round(r, 6),
                "mean": round(mx, 4),
                "std_pop_ddof0": round(math.sqrt(vx), 4),
            }
        )
    correlations.sort(key=lambda d: abs(d["r_point_biserial"]), reverse=True)

    order_map = {
        "burnout_score": ["(-inf, 3.0)", "[3.0, 5.0)", "[5.0, 7.0)", "[7.0, 8.5)", "[8.5, +inf)"],
        "engagement_score": ["(-inf, 3.0)", "[3.0, 5.0)", "[5.0, 7.0)", "[7.0, 8.5)", "[8.5, +inf)"],
        "overtime_hours_per_week": ["[0, 2)", "[2, 5)", "[5, 10)", "[10, 15)", "[15, +inf)"],
        "work_mode": ["Hybrid", "Onsite", "Remote"],
        "monthly_income": ["(-inf, 4000)", "[4000, 7000)", "[7000, 11000)", "[11000, +inf)"],
        "uses_ai_tools_at_work": ["False", "True"],
    }
    binned_attrition = {}
    for col, keys in order_map.items():
        binned_attrition[col] = [
            {
                "bin": k,
                "n_rows": groups[col][k][0],
                "n_yes": groups[col][k][1],
                "share_pct": round(100.0 * groups[col][k][0] / n, 4),
                "attrition_rate_pct": round(100.0 * groups[col][k][1] / groups[col][k][0], 4)
                if groups[col][k][0]
                else 0.0,
            }
            for k in keys
        ]

    report = {
        "n_rows": n,
        "n_yes": sy,
        "n_no": n - sy,
        "prevalence_yes_pct": round(100.0 * sy / n, 4),
        "duplicate_feature_rows": duplicate_feature_rows,
        "point_biserial_correlations": correlations,
        "binned_attrition": binned_attrition,
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
    print(json.dumps({"stage": "eda", "n_rows": n, "n_yes": sy, "duplicate_feature_rows": duplicate_feature_rows}))
    return report


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)

    p_eda = sub.add_parser("eda")
    p_eda.add_argument("--train", required=True)
    p_eda.add_argument("--out", default=None)

    p_lm = sub.add_parser("lm")
    p_lm.add_argument("--train", required=True)
    p_lm.add_argument("--test", required=True)
    p_lm.add_argument("--orig", default=None)
    p_lm.add_argument("--model", default="gpt2")
    p_lm.add_argument("--seed", type=int, required=True)
    p_lm.add_argument("--fold", type=int, required=True)
    p_lm.add_argument("--out", required=True)

    p_p11 = sub.add_parser("p11")
    p_p11.add_argument("--input-root", required=True)
    p_p11.add_argument("--out-dir", required=True)
    p_p11.add_argument("--lam", type=float, default=1e-4)

    p_x602 = sub.add_parser("x602")
    p_x602.add_argument("--input-root", required=True)
    p_x602.add_argument("--out-dir", required=True)
    p_x602.add_argument("--ridge-init", type=float, default=1e-3)

    p_blend = sub.add_parser("blend")
    p_blend.add_argument("--test-ids", required=True)
    p_blend.add_argument("--x602", required=True)
    p_blend.add_argument("--p11-own", required=True)
    p_blend.add_argument("--x470-raw", nargs="+", required=True)
    p_blend.add_argument("--s9009-raw", nargs="+", required=True)
    p_blend.add_argument("--x444-raw", nargs="+", required=True)
    p_blend.add_argument("--out", required=True)

    args = parser.parse_args()
    t0 = time.time()

    if args.stage == "eda":
        run_eda_report(args.train, args.out)
    elif args.stage == "lm":
        train_and_score_causal_lm(
            args.train, args.test, args.orig, args.model, args.seed, args.fold, args.out
        )
    elif args.stage == "p11":
        auc_val = run_p11_own_stack(args.input_root, args.out_dir, args.lam)
        print(json.dumps({"stage": "p11_own", "oof_auc": round(auc_val, 6), "sec": round(time.time() - t0, 1)}))
    elif args.stage == "x602":
        auc_val = run_x602_smooth_auc_stack(args.input_root, args.out_dir, args.ridge_init)
        print(json.dumps({"stage": "x602_mean", "oof_auc": round(auc_val, 6), "sec": round(time.time() - t0, 1)}))
    elif args.stage == "blend":
        build_x_final_super_01(
            args.test_ids,
            args.x602,
            args.p11_own,
            args.x470_raw,
            args.s9009_raw,
            args.x444_raw,
            args.out,
        )


if __name__ == "__main__":
    main()
