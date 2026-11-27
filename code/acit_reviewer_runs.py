# ============================================================================
#  ACIT'26 revision -- analyses requested by the reviewers for
#  "When Standardisation Hides the Signal" (ToN_IoT, MLP L4N50, SGD).
#
#  Re-uses the data pipeline of rerun_v3_3_cell.py unchanged (same files, per-class
#  chronological split, duplicate groups, conflict policy, sampling caps, encoding,
#  z-scoring of every input column with training statistics). Put this file next to
#  rerun_v3_3_cell.py (or set ACIT_PIPELINE to its folder). Nothing below uses test
#  data to choose a model: lr is selected per seed on validation macro-F1.
#
#  Parts (ACIT_PARTS, comma list; default core,dist,shap,neardup):
#    core     none vs slog, L4N50, lr in P3_LRS chosen on validation. Test macro-F1,
#             benign FPR / attack FNR, calibration (ECE 15 bins, Brier, NLL), the
#             pre-specified compression measure, per seed and cell.   [Minor 2, 3]
#    dist     seed 0: distribution of z-scored numeric fields on training rows,
#             none vs slog -> fig_distributions.pdf                    [Minor 1]
#    shap     field-level Shapley values (sampling approximation, interventional
#             background) for none vs slog, standard arm, both tasks  [Minor 4]
#    neardup  near-duplicate conflict audit on the full data (grid in slog space,
#             two offset grids per tolerance) + benign recall by stratum [Major 3]
#    tabdl    (PyTorch) MLP+BatchNorm, ResNet, FT-Transformer, MLP with piecewise-
#             linear encoding; none vs slog inputs                   [Major 4]
#  External validity [Major 2]: run 'core,dist,neardup' with P3_DATASET=EdgeIIoTset
#  or CICIoT2023 and the matching P3_ROOT.
#
#  Output folder ACIT_OUT: records.jsonl (one line per trained/evaluated model),
#  summary.json, tables.md, macros.tex (numbers for the paper), fig_*.pdf, *.csv.
#  Effect sizes for any per-run table (e.g. the 960-network logs of the paper):
#       python acit_reviewer_runs.py effect-sizes runs.csv
#  (columns: cell,condition,seed,macro_f1; reference condition 'none').
# ============================================================================
import os, sys, json, time, math
import numpy as np, pandas as pd

ACIT_OUT = os.environ.get('ACIT_OUT', '/kaggle/working/acit_results')
PARTS = [p.strip() for p in os.environ.get('ACIT_PARTS', 'core,dist,shap,neardup').split(',') if p.strip()]
CONDS = [c.strip() for c in os.environ.get('ACIT_CONDS', 'none,slog').split(',') if c.strip()]
ARCH = tuple(int(x) for x in os.environ.get('ACIT_ARCH', '4,50').split(','))      # (layers, width)
SHAP_SEEDS = int(os.environ.get('ACIT_SHAP_SEEDS', 3))
SHAP_N = int(os.environ.get('ACIT_SHAP_N', 400))           # explained test rows per model
SHAP_M = int(os.environ.get('ACIT_SHAP_M', 32))            # permutations per row
SHAP_BG = int(os.environ.get('ACIT_SHAP_BG', 100))         # background rows (training)
DELTAS = [float(x) for x in os.environ.get('ACIT_DELTAS', '0.05,0.1,0.25,0.5').split(',') if x.strip()]
TABDL_MODELS = [m.strip() for m in os.environ.get('ACIT_TABDL_MODELS', 'mlp_bn,resnet,ftt,mlp_ple').split(',') if m.strip()]
TABDL_SEEDS = int(os.environ.get('ACIT_TABDL_SEEDS', 3))
TABDL_EPOCHS = int(os.environ.get('ACIT_TABDL_EPOCHS', 30))
ECE_BINS = 15
VOLUME = ['src_bytes', 'dst_bytes', 'src_pkts', 'dst_pkts', 'src_ip_bytes', 'dst_ip_bytes', 'duration']


# ---------------------------------------------------------------- effect sizes (stand-alone)
def rank_biserial(d):
    """Matched-pairs rank-biserial correlation (Kerby 2014): (R+ - R-)/(R+ + R-), zero differences dropped."""
    from scipy.stats import rankdata
    d = np.asarray(d, float); d = d[d != 0]
    if not len(d):
        return 0.0
    r = rankdata(np.abs(d))
    rp, rm = r[d > 0].sum(), r[d < 0].sum()
    return float((rp - rm) / (rp + rm))


def paired_effect(x, y):
    """y - x over seeds: mean, t-based 95% CI, sd of differences, Cohen's d_z, rank-biserial r, Wilcoxon p,
    share of seeds with y > x."""
    from scipy import stats
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = y - x; n = len(d)
    m, s = float(d.mean()), float(d.std(ddof=1)) if n > 1 else float('nan')
    h = float(stats.t.ppf(0.975, n - 1) * s / math.sqrt(n)) if n > 1 else float('nan')
    try:
        p = float(stats.wilcoxon(y, x).pvalue) if n > 1 and np.any(d != 0) else 1.0
    except ValueError:
        p = float('nan')
    return dict(n=n, mean_diff=m, ci_lo=m - h, ci_hi=m + h, sd_diff=s, d_z=m / s if s > 0 else float('inf') * np.sign(m),
                r_rb=rank_biserial(d), wilcoxon_p=p, share_positive=float((d > 0).mean()))


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); out = np.empty_like(ps); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j])); out[j] = run
    return out


def effect_size_table(df, ref='none'):
    rows = []
    for cell, g in df.groupby('cell'):
        base = g[g.condition == ref].set_index('seed')['macro_f1']
        cell_rows = []
        for cond, h in g[g.condition != ref].groupby('condition'):
            h = h.set_index('seed')['macro_f1']
            seeds = sorted(set(base.index) & set(h.index))
            e = paired_effect(base.loc[seeds].values, h.loc[seeds].values)
            cell_rows.append(dict(cell=cell, condition=cond, **e))
        if cell_rows:
            adj = holm([r['wilcoxon_p'] for r in cell_rows])
            for r, a in zip(cell_rows, adj):
                r['wilcoxon_p_holm'] = float(a)
        rows += cell_rows
    return pd.DataFrame(rows)


if __name__ == '__main__' and len(sys.argv) >= 3 and sys.argv[1] == 'effect-sizes':
    # Paper convention for the 960-network logs: cell in {stdbin, stdmul, ddbin, ddmul};
    # condition in {none, slog, quantile, winsorise, slog_top6, slog_top3, none_adam, slog_adam}.
    t = effect_size_table(pd.read_csv(sys.argv[2]))
    pd.set_option('display.width', 200)
    print(t.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    base = os.path.splitext(sys.argv[2])[0]
    t.to_csv(base + '_effect_sizes.csv', index=False)
    with open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[2])), 'macros_main.tex'), 'w') as f:
        f.write(f'% generated by acit_reviewer_runs.py effect-sizes {os.path.basename(sys.argv[2])}\n')
        for r in t.itertuples():
            for k, fmt in (('mean_diff', '${:+.3f}$'), ('ci_lo', '${:.3f}$'), ('ci_hi', '${:.3f}$'), ('d_z', '${:.1f}$'),
                           ('r_rb', '${:.2f}$'), ('wilcoxon_p_holm', '${:.3f}$'), ('share_positive', '${:.1f}$')):
                f.write('\\expandafter\\def\\csname acit@main.%s.%s.%s\\endcsname{%s}\n'
                        % (r.cell, r.condition, k, fmt.format(getattr(r, k))))
    sys.exit(0)

# ---------------------------------------------------------------- pipeline import
sys.path.insert(0, os.environ.get('ACIT_PIPELINE', os.path.dirname(os.path.abspath(__file__))))
import rerun_v3_3_cell as R                                   # noqa: E402  (reads the P3_* variables)
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix   # noqa: E402

SEEDS = int(os.environ.get('ACIT_SEEDS', R.SEEDS))
os.makedirs(ACIT_OUT, exist_ok=True)
LOG = open(os.path.join(ACIT_OUT, 'records.jsonl'), 'a')


def emit(rec):
    LOG.write(R.jdump(rec) + '\n'); LOG.flush()


def softmax_forward(X, W, b):
    z = R.forward(X, W, b); z = z - z.max(1, keepdims=True); p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def proba(Xn, ix, W, b):
    out = [softmax_forward(Xn[ix[s:s + 20000]], W, b) for s in range(0, len(ix), 20000)]
    return np.vstack(out) if out else np.zeros((0, W[-1].shape[1]), np.float32)


# ---------------------------------------------------------------- calibration
def calibration(P, yt, classes):
    """Top-label ECE (equal-width bins), Brier score, NLL. Rows whose class is unseen in training are excluded."""
    idx = np.searchsorted(classes, yt); idx = np.minimum(idx, len(classes) - 1)
    ok = classes[idx] == yt
    P, idx = P[ok], idx[ok]
    n = len(idx)
    conf = P.max(1); pred = P.argmax(1); corr = (pred == idx).astype(float)
    edges = np.linspace(0, 1, ECE_BINS + 1)
    bi = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, ECE_BINS - 1)
    ece, bins = 0.0, []
    for k in range(ECE_BINS):
        m = bi == k
        if m.any():
            ece += m.mean() * abs(corr[m].mean() - conf[m].mean())
            bins.append((float(edges[k]), float(edges[k + 1]), int(m.sum()), float(conf[m].mean()), float(corr[m].mean())))
    onehot = np.zeros_like(P); onehot[np.arange(n), idx] = 1
    brier = float(((P - onehot) ** 2).sum(1).mean())
    nll = float(-np.log(np.clip(P[np.arange(n), idx], 1e-12, 1)).mean())
    out = dict(ece=float(ece), brier=brier, nll=nll, n_calib=int(n), n_unseen_excluded=int((~ok).sum()), reliability=bins)
    if P.shape[1] == 2:                                             # binary: Brier on P(attack) as usually reported
        out['brier_binary'] = float(((P[:, 1] - (idx == 1)) ** 2).mean())
    return out


# ---------------------------------------------------------------- training (fork pool, as in the pipeline)
CELLS = {}


def _job(j):
    key, lr, seed = j
    D = CELLS[key]
    L, N = ARCH
    r = R.train_search(D['Xn'], D['y'], D['part'], L, N, lr, seed)
    r.update(key=key, lr=lr, seed=seed)
    return r


def train_cells(seed):
    jobs = [(k, lr, seed) for k in CELLS for lr in R.LRS]
    ctx = R.mp.get_context('fork')
    with ctx.Pool(R.NJOBS, initializer=R._init_worker) as pool:
        res = list(pool.imap_unordered(_job, jobs))
    best = {}
    for r in res:                                                   # validation only; ties -> smaller lr
        k = r['key']
        if k not in best or (-r['val_macro_f1'], r['lr']) < (-best[k]['val_macro_f1'], best[k]['lr']):
            best[k] = r
    return best, res


def numeric_cols(fnames, num_cols):
    s = set(num_cols)
    return [i for i, n in enumerate(fnames) if n in s]


def field_groups(fnames, num_cols, cat_cols):
    """Map every input column to its raw field: numeric value + its _missing indicator; one-hot block of a
    categorical field (names 'field=value')."""
    num, cat = set(num_cols), set(cat_cols)
    fld = []
    for n in fnames:
        if n in num:
            fld.append(n)
        elif n.endswith('_missing') and n[:-8] in num:
            fld.append(n[:-8])
        elif '=' in n and n.split('=', 1)[0] in cat:
            fld.append(n.split('=', 1)[0])
        else:
            fld.append(n)
    names = list(dict.fromkeys(fld))
    return names, np.array([names.index(f) for f in fld])


# ---------------------------------------------------------------- Shapley values (field level)
def shapley_fields(Xn, W, b, explain_ix, bg_ix, col_field, F, M, seed):
    """Sampling approximation of interventional Shapley values (Strumbelj & Kononenko 2014) over raw fields.
    Returns phi[n_explain, F, C] for the class-probability outputs; phi sums to f(x) - mean_m f(z_m)."""
    rng = np.random.default_rng(seed)
    C = W[-1].shape[1]
    phi = np.zeros((len(explain_ix), F, C))
    for s0 in range(0, len(explain_ix), 16):
        rows = explain_ix[s0:s0 + 16]; r = len(rows)
        x = Xn[rows]                                                 # r x D
        z = Xn[rng.choice(bg_ix, (r, M))]                            # r x M x D
        perm = np.argsort(rng.random((r, M, F)), axis=2)             # r x M x F (field order)
        rank = np.argsort(perm, axis=2)                              # position of each field
        k = np.arange(F + 1)[None, None, :, None]                    # number of fields taken from x
        take_f = rank[:, :, None, :] < k                             # r x M x (F+1) x F
        take_c = take_f[..., col_field]                              # r x M x (F+1) x D
        H = np.where(take_c, x[:, None, None, :], z[:, :, None, :]).astype(np.float32)
        out = softmax_forward(H.reshape(-1, H.shape[-1]), W, b).reshape(r, M, F + 1, C)
        dlt = out[:, :, 1:, :] - out[:, :, :-1, :]                   # contribution of field perm[..., j]
        for i in range(r):
            acc = np.zeros((F, C))
            for m in range(M):
                acc[perm[i, m]] += dlt[i, m]
            phi[s0 + i] = acc / M
    return phi


# ---------------------------------------------------------------- near-duplicate keys (full data)
def near_conflict_flags(files, I, deltas):
    """Row-level flags: does the row's quantised feature vector also occur with the other binary label?
    Numeric fields: floor(slog(x)/delta + offset), offsets 0 and 0.5 (two grids; flag = either grid);
    categorical fields: exact stripped text; missing values: own code. Computed on the full data."""
    feats, numeric = I['feats'], I['numeric']
    allmiss = set(I['schema']['features_all_missing'])
    use = [(c, numeric[j]) for j, c in enumerate(feats) if c not in allmiss]
    keys = {(d, o): [] for d in deltas for o in (0.0, 0.5)}
    ci = 0
    for fi, fp in enumerate(files):
        hm = I['hms'][fi]
        for ch in pd.read_csv(fp, usecols=[hm[c] for c, _ in use], chunksize=R.CHUNK, low_memory=False):
            ch.columns = [c.strip().lower() for c in ch.columns]
            assert len(ch) == I['chunk_lens'][ci], 'file changed between passes'; ci += 1
            cat_h, num_v = [], []
            for c, isnum in use:
                if isnum:
                    v = pd.to_numeric(ch[c], errors='coerce').to_numpy(dtype=np.float64, na_value=np.nan)
                    num_v.append(np.sign(v) * np.log1p(np.abs(v)))
                else:
                    st = ch[c].astype(str).str.strip()
                    st = st.where(~st.str.lower().isin(R.PLACEHOLDERS), '<missing>')
                    cat_h.append(pd.util.hash_array(st.to_numpy(dtype=object)).astype(np.int64))
            for (d, o) in keys:
                cols = list(cat_h)
                for v in num_v:
                    q = np.floor(v / d + o)
                    cols.append(np.where(np.isnan(q), np.iinfo(np.int64).min, q).astype(np.int64))
                keys[(d, o)].append(pd.util.hash_pandas_object(pd.DataFrame(np.column_stack(cols)), index=False).to_numpy())
        R.log(f'neardup keys {fi + 1}/{len(files)}')
    valid, yb = I['valid'], I['ybin'].astype(np.int64)
    v = np.where(valid)[0]
    flags = {}
    for d in deltas:
        f = np.zeros(len(yb), bool)
        for o in (0.0, 0.5):
            k = np.concatenate(keys.pop((d, o)))
            g, _ = pd.factorize(k[v]); G = int(g.max()) + 1
            size = np.bincount(g, minlength=G); sb = np.bincount(g, weights=yb[v], minlength=G)
            conf = (sb > 0) & (sb < size)
            f[v] |= conf[g]
        flags[d] = f
    return flags


# ---------------------------------------------------------------- distributions figure
def plot_distributions(store, path):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fields = [f for f in VOLUME if f in store['none'] and f in store['slog']]
    if not fields:
        return
    nc = 4; nr = int(math.ceil(len(fields) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(7.0, 1.75 * nr), squeeze=False)
    edges = np.linspace(-2, 4, 121)
    for a, f in zip(axes.ravel(), fields):
        for cond, kw in (('none', dict(color='0.55', alpha=0.8, label='z-score only')),
                         ('slog', dict(color='black', histtype='step', lw=1.0, label='SLOG + z-score'))):
            z = np.clip(store[cond][f], edges[0], edges[-1])
            a.hist(z, bins=edges, weights=np.full(len(z), 1 / len(z)), **kw)
        a.set_yscale('log'); a.set_ylim(1e-5, 1.5)
        a.set_title(f"{f.replace('_', ' ')}  (bulk {np.mean(np.abs(store['none'][f]) < 0.05):.2f} / "
                    f"{np.mean(np.abs(store['slog'][f]) < 0.05):.2f})", fontsize=7)
        a.tick_params(labelsize=6); a.set_xlabel('z (clipped to [-2, 4])', fontsize=6)
    for a in axes.ravel()[len(fields):]:
        a.axis('off')
    axes.ravel()[0].set_ylabel('share of rows', fontsize=6)
    h, l = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower right', fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_reliability(rel, path):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cells = [c for c in ('standard/binary', 'standard/multiclass', 'group_dedup/binary', 'group_dedup/multiclass') if c in rel]
    if not cells:
        return
    fig, axes = plt.subplots(1, len(cells), figsize=(1.75 * len(cells), 1.9), squeeze=False)
    for a, c in zip(axes.ravel(), cells):
        a.plot([0, 1], [0, 1], ':', color='0.6', lw=0.8)
        for cond, kw in (('none', dict(color='0.5', marker='o', ms=2.5)), ('slog', dict(color='black', marker='s', ms=2.5))):
            bins = rel[c].get(cond)
            if bins:
                a.plot([x[3] for x in bins], [x[4] for x in bins], lw=0.9, label=cond, **kw)
        a.set_title(c.replace('group_dedup', 'dedup').replace('standard', 'std'), fontsize=7)
        a.set_xlabel('confidence', fontsize=6); a.tick_params(labelsize=6); a.set_xlim(0, 1); a.set_ylim(0, 1)
    axes.ravel()[0].set_ylabel('accuracy', fontsize=6); axes.ravel()[0].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_shap(imp, path, top=10):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cells = [c for c in ('standard/binary', 'standard/multiclass') if c in imp]
    if not cells:
        return
    fig, axes = plt.subplots(1, len(cells), figsize=(3.5 * len(cells), 2.6), squeeze=False)
    for a, c in zip(axes.ravel(), cells):
        none, slog = imp[c]['none'], imp[c]['slog']
        order = sorted(set(none) | set(slog), key=lambda f: -(none.get(f, 0) + slog.get(f, 0)))[:top][::-1]
        y = np.arange(len(order))
        a.barh(y - 0.2, [none.get(f, 0) for f in order], 0.4, color='0.6', label='z-score only')
        a.barh(y + 0.2, [slog.get(f, 0) for f in order], 0.4, color='black', label='SLOG + z-score')
        a.set_yticks(y); a.set_yticklabels([f.replace('_', ' ') for f in order], fontsize=6)
        a.tick_params(axis='x', labelsize=6); a.set_xlabel('mean |Shapley value| (class probability)', fontsize=6)
        a.set_title(c.replace('standard', 'std'), fontsize=7)
    axes.ravel()[0].legend(fontsize=6, frameon=False, loc='lower right')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ---------------------------------------------------------------- modern tabular DL (PyTorch)
def tabdl_train(name, Xn, y, part, num_idx, seed, log):
    import torch, torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tr, va, te = (np.where(part == p)[0] for p in (0, 1, 2))
    classes = np.unique(y[tr]); C = len(classes); yi = np.searchsorted(classes, y)
    X = Xn.astype(np.float32); D = X.shape[1]
    if name == 'mlp_ple':                                            # piecewise-linear encoding, 16 quantile bins
        enc = []
        for j in num_idx:
            q = np.unique(np.quantile(X[tr, j], np.linspace(0, 1, 17)))
            if len(q) < 3:
                continue
            lo, hi = q[:-1], q[1:]
            e = np.clip((X[:, j:j + 1] - lo) / np.maximum(hi - lo, 1e-9), 0, 1)
            enc.append(e.astype(np.float32))
        keep = np.setdiff1d(np.arange(D), num_idx)
        X = np.hstack([X[:, keep]] + enc); D = X.shape[1]

    class ResBlock(nn.Module):
        def __init__(s, d, h, p):
            super().__init__(); s.f = nn.Sequential(nn.BatchNorm1d(d), nn.Linear(d, h), nn.ReLU(), nn.Dropout(p),
                                                    nn.Linear(h, d), nn.Dropout(p))

        def forward(s, x):
            return x + s.f(x)

    class FTT(nn.Module):
        def __init__(s, D, C, d=64, blocks=2, heads=4):
            super().__init__()
            s.w = nn.Parameter(torch.randn(D, d) / math.sqrt(d)); s.b = nn.Parameter(torch.zeros(D, d))
            s.cls = nn.Parameter(torch.randn(1, 1, d) / math.sqrt(d))
            layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.1, batch_first=True,
                                               norm_first=True, activation='gelu')
            s.enc = nn.TransformerEncoder(layer, blocks); s.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, C))

        def forward(s, x):
            t = x[:, :, None] * s.w[None] + s.b[None]                # one token per input column
            t = torch.cat([s.cls.expand(len(x), -1, -1), t], 1)
            return s.head(s.enc(t)[:, 0])

    if name == 'mlp_bn':
        layers, d = [], D
        for _ in range(ARCH[0]):
            layers += [nn.Linear(d, ARCH[1]), nn.BatchNorm1d(ARCH[1]), nn.ReLU()]; d = ARCH[1]
        net = nn.Sequential(*layers, nn.Linear(d, C)); opt_name, lrs = 'sgd', R.LRS
    elif name == 'mlp_ple':
        layers, d = [], D
        for _ in range(ARCH[0]):
            layers += [nn.Linear(d, ARCH[1]), nn.ReLU()]; d = ARCH[1]
        net = nn.Sequential(*layers, nn.Linear(d, C)); opt_name, lrs = 'adamw', [1e-3]
    elif name == 'resnet':
        net = nn.Sequential(nn.Linear(D, 128), ResBlock(128, 256, 0.1), ResBlock(128, 256, 0.1),
                            nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, C)); opt_name, lrs = 'adamw', [1e-3]
    elif name == 'ftt':
        net = FTT(D, C); opt_name, lrs = 'adamw', [1e-4]
    else:
        raise ValueError(name)
    init = {k: v.clone() for k, v in net.state_dict().items()}
    Xt = torch.from_numpy(X); yt = torch.from_numpy(yi.astype(np.int64))
    best_all = None
    for lr in lrs:
        net.load_state_dict(init); net.to(dev)
        opt = (torch.optim.SGD(net.parameters(), lr=lr) if opt_name == 'sgd'
               else torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5))
        g = torch.Generator().manual_seed(1000 + seed)

        def pred(ix):
            net.eval(); out = []
            with torch.no_grad():
                for s in range(0, len(ix), 8192):
                    out.append(torch.softmax(net(Xt[ix[s:s + 8192]].to(dev)), 1).cpu().numpy())
            return np.vstack(out)
        best, best_ep, bad, snap = -1.0, 0, 0, None
        for ep in range(1, TABDL_EPOCHS + 1):
            net.train(); order = tr[torch.randperm(len(tr), generator=g).numpy()]
            for s in range(0, len(order), 512):
                jb = order[s:s + 512]
                if len(jb) < 2:
                    continue
                opt.zero_grad(); loss = nn.functional.cross_entropy(net(Xt[jb].to(dev)), yt[jb].to(dev)); loss.backward(); opt.step()
            f = f1_score(yi[va], pred(va).argmax(1), average='macro', zero_division=0)
            if f > best + 1e-4:
                best, best_ep, bad = float(f), ep, 0; snap = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= R.PATIENCE and ep >= R.MIN_EPOCHS:
                    break
        if best_all is None or best > best_all[0]:
            best_all = (best, lr, best_ep, snap)
    net.load_state_dict(best_all[3]); net.to(dev)
    net.eval()
    with torch.no_grad():
        P = np.vstack([torch.softmax(net(Xt[te[s:s + 8192]].to(dev)), 1).cpu().numpy() for s in range(0, len(te), 8192)])
    yp = classes[P.argmax(1)]
    tc = np.unique(y[te])
    return dict(model=name, optimiser=opt_name, lr=best_all[1], best_epoch=best_all[2], val_macro_f1=best_all[0],
                macro_f1=float(f1_score(y[te], yp, labels=tc, average='macro', zero_division=0)),
                params=int(sum(p.numel() for p in net.parameters())), device=dev, **{k: v for k, v in calibration(P, y[te], classes).items() if k != 'reliability'})


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    files = R.csv_files()
    R.log(f'ACIT analyses | dataset={R.DATASET} split={R.SPLIT_MODE} parts={PARTS} conds={CONDS} arch={ARCH} '
          f'lrs={R.LRS} seeds={SEEDS} out={ACIT_OUT}')
    I = R.pass1(files)
    GR = R.build_groups(I)
    tpart = None
    if R.SPLIT_MODE == 'class_time':
        tpart, _ = R.class_time_partition(I, GR)
    elif R.SPLIT_MODE == 'global_time':
        tpart, _ = R.time_partition(I, GR)
    emit(dict(kind='acit_config', dataset=R.DATASET, split=R.STD_SPLIT, parts=PARTS, conds=CONDS, arch=ARCH, lrs=R.LRS,
              seeds=SEEDS, optimiser=R.OPTIMISER, deltas=DELTAS, shap=dict(seeds=SHAP_SEEDS, n=SHAP_N, m=SHAP_M, bg=SHAP_BG),
              pipeline=R.CODE_VERSION, audit=GR['audit']))
    exact = np.zeros(len(I['ybin']), bool)
    ok = GR['gcode'] >= 0
    exact[ok] = GR['conf_bin'][GR['gcode'][ok]]
    near = {}
    if 'neardup' in PARTS:
        near = near_conflict_flags(files, I, DELTAS)
        nm = np.array([R.is_benign(n) for n in I['names']])[I['type']]
        summ = {}
        for d, f in near.items():
            s = dict(rows_in_conflicting_groups=float(f[I['valid']].mean()), exact=float(exact[I['valid']].mean()))
            if tpart is not None:
                for p, pn in enumerate(('train', 'val', 'test')):
                    m = nm & (tpart == p)
                    s[f'normal_{pn}_near'] = float(f[m].mean()) if m.any() else None
                    s[f'normal_{pn}_exact'] = float(exact[m].mean()) if m.any() else None
            summ[str(d)] = s
        emit(dict(kind='acit_neardup_audit', dataset=R.DATASET, by_delta=summ))
        R.log('near-duplicate audit', summ)
    SELS = {s: R.build_selections(I, GR, s, tpart)[0] for s in range(SEEDS)}
    need = np.unique(np.concatenate([x['gid'] for d in SELS.values() for x in d.values()]))
    del GR
    RAW = R.pass2(files, I, need)
    cls_names = I['names']
    dist_store, rel_store, shap_store = {'none': {}, 'slog': {}}, {}, {}
    for seed in range(SEEDS):
        CELLS.clear(); meta = {}
        for (arm, task), sel in SELS[seed].items():
            for cond in CONDS:
                key = (arm, task, cond)
                twin = (arm, 'binary', cond)
                if task == 'multiclass' and twin in CELLS and SELS[seed][(arm, 'binary')] is sel:
                    CELLS[key] = dict(CELLS[twin], y=sel['ytype']); meta[key] = meta[twin]; continue
                R.NUM_TRANSFORM = cond
                X, fnames, info = R.featurise(RAW, sel)
                tr = sel['part'] == 0
                mu = X[tr].mean(0); sd = X[tr].std(0); sd[sd < 1e-6] = 1
                Xn = ((X - mu) / sd).astype(np.float32); del X
                CELLS[key] = dict(Xn=Xn, part=sel['part'], y=sel['ytype'] if task == 'multiclass' else sel['ybin'],
                                  gid=sel['gid'], ytype=sel['ytype'])
                nidx = numeric_cols(fnames, RAW['num_cols'])
                bulk = {fnames[j]: float(np.mean(np.abs(Xn[tr, j]) < 0.05)) for j in nidx}
                p99 = {fnames[j]: float(np.percentile(np.abs(Xn[tr, j]), 99)) for j in nidx}
                meta[key] = dict(fnames=fnames, nidx=nidx, compression=float(np.mean(list(bulk.values()))) if bulk else None,
                                 bulk=bulk, p99_abs_z=p99)
                if 'dist' in PARTS and seed == 0 and arm == 'standard' and task == 'binary':
                    trix = np.where(tr)[0]
                    for j in nidx:
                        dist_store[cond][fnames[j]] = Xn[trix, j].copy()
        R.NUM_TRANSFORM = 'slog'
        if 'core' in PARTS or 'shap' in PARTS:
            best, allr = train_cells(seed)
            for r in allr:
                emit(dict(kind='acit_val', dataset=R.DATASET, seed=seed, arm=r['key'][0], task=r['key'][1], cond=r['key'][2],
                          lr=r['lr'], val_macro_f1=r['val_macro_f1'], best_epoch=r['best_epoch'], stopped_epoch=r['stopped_epoch'],
                          train_f1_at_best=next((c[1] for c in r['curve'] if c[0] == r['best_epoch']), None)))
            for key, r in sorted(best.items()):
                arm, task, cond = key; D = CELLS[key]
                te = np.where(D['part'] == 2)[0]
                W, b = r['weights']; classes = r['train_classes']
                P = proba(D['Xn'], te, W, b); yp = classes[P.argmax(1)]; yt = D['y'][te]
                tc = np.unique(yt); labels = np.union1d(tc, classes)
                pr, rc, f1c, sup = precision_recall_fscore_support(yt, yp, labels=labels, zero_division=0)
                names = cls_names if task == 'multiclass' else np.array(['benign', 'attack'], dtype=object)
                rec = dict(kind='acit_test', dataset=R.DATASET, seed=seed, arm=arm, task=task, cond=cond, lr=r['lr'],
                           val_macro_f1=r['val_macro_f1'], best_epoch=r['best_epoch'],
                           train_f1_at_best=next((c[1] for c in r['curve'] if c[0] == r['best_epoch']), None),
                           macro_f1=float(f1_score(yt, yp, labels=tc, average='macro', zero_division=0)),
                           compression=meta[key]['compression'], p99_abs_z=meta[key]['p99_abs_z'],
                           per_class={str(names[l]): dict(precision=float(a), recall=float(q), f1=float(f), support=int(s))
                                      for l, a, q, f, s in zip(labels, pr, rc, f1c, sup)})
                cal = calibration(P, yt, classes); rec.update(cal)
                if task == 'binary':
                    ben = yt == 0
                    rec['fpr'] = float((yp[ben] == 1).mean()) if ben.any() else None
                    rec['fnr'] = float((yp[~ben] == 0).mean()) if (~ben).any() else None
                    g = D['gid'][te]
                    strata = {'exact_conflict': exact[g] & ben, 'consistent_exact': ~exact[g] & ben}
                    for d, f in near.items():
                        strata[f'near_only_{d}'] = f[g] & ~exact[g] & ben
                        strata[f'consistent_near_{d}'] = ~f[g] & ben
                    rec['benign_recall_by_stratum'] = {k: dict(n=int(m.sum()), recall=float((yp[m] == 0).mean()) if m.any() else None)
                                                       for k, m in strata.items()}
                emit(rec)
                rel_store.setdefault(f'{arm}/{task}', {}).setdefault(cond, cal['reliability']) if seed == 0 else None
                R.log(f'seed {seed} {arm}/{task}/{cond}: lr {r["lr"]} val {r["val_macro_f1"]:.4f} test {rec["macro_f1"]:.4f} '
                      f'ECE {cal["ece"]:.4f} compression {meta[key]["compression"]}')
                if 'shap' in PARTS and seed < SHAP_SEEDS and arm == 'standard':
                    fn = meta[key]['fnames']
                    fields, col_field = field_groups(fn, RAW['num_cols'], RAW['cat_cols'])
                    rng = np.random.default_rng(500 + seed)
                    tr_ix = np.where(D['part'] == 0)[0]
                    bg = rng.choice(tr_ix, min(SHAP_BG, len(tr_ix)), replace=False)
                    ex = rng.choice(te, min(SHAP_N, len(te)), replace=False)
                    phi = shapley_fields(D['Xn'], W, b, ex, bg, col_field, len(fields), SHAP_M, 900 + seed)
                    imp = np.abs(phi[:, :, 1]).mean(0) if task == 'binary' else np.abs(phi).mean((0, 2))
                    emit(dict(kind='acit_shap', dataset=R.DATASET, seed=seed, arm=arm, task=task, cond=cond,
                              fields=fields, mean_abs_phi=imp.tolist(), n_explained=int(len(ex)), m=SHAP_M, bg=int(len(bg))))
                    s = shap_store.setdefault(f'{arm}/{task}', {}).setdefault(cond, {})
                    for f_, v_ in zip(fields, imp):
                        s.setdefault(f_, []).append(float(v_))
        if 'tabdl' in PARTS and seed < TABDL_SEEDS:
            for key in sorted(k for k in CELLS):
                D = CELLS[key]
                for m in TABDL_MODELS:
                    tt = time.time()
                    out = tabdl_train(m, D['Xn'], D['y'], D['part'], meta[key]['nidx'], seed, R.log)
                    out.update(kind='acit_tabdl', dataset=R.DATASET, seed=seed, arm=key[0], task=key[1], cond=key[2],
                               seconds=time.time() - tt)
                    emit(out)
                    R.log(f'tabdl seed {seed} {"/".join(key)} {m}: test {out["macro_f1"]:.4f} ({out["seconds"]:.0f}s)')
        CELLS.clear()
    if dist_store['none']:
        plot_distributions(dist_store, os.path.join(ACIT_OUT, 'fig_distributions.pdf'))
        pd.DataFrame([dict(field=f, cond=c, bulk_abs_z_lt_0_05=float(np.mean(np.abs(v) < 0.05)), p99_abs_z=float(np.percentile(np.abs(v), 99)),
                           iqr_z=float(np.subtract(*np.percentile(v, [75, 25]))), max_abs_z=float(np.abs(v).max()))
                      for c, d in dist_store.items() for f, v in d.items()]).to_csv(os.path.join(ACIT_OUT, 'distributions.csv'), index=False)
    if rel_store:
        plot_reliability(rel_store, os.path.join(ACIT_OUT, 'fig_reliability.pdf'))
    if shap_store:
        imp = {c: {cond: {f: float(np.mean(v)) for f, v in d.items()} for cond, d in v2.items()} for c, v2 in shap_store.items()}
        plot_shap(imp, os.path.join(ACIT_OUT, 'fig_shap.pdf'))
    LOG.flush()
    summarise(os.path.join(ACIT_OUT, 'records.jsonl'), ACIT_OUT)
    R.log(f'done in {(time.time() - t0) / 60:.1f} min -> {ACIT_OUT}')


# ---------------------------------------------------------------- summaries and LaTeX macros
CELL_TAG = {('standard', 'binary'): 'stdbin', ('standard', 'multiclass'): 'stdmul',
            ('group_dedup', 'binary'): 'ddbin', ('group_dedup', 'multiclass'): 'ddmul'}


def summarise(path, out_dir):
    from scipy.stats import spearmanr
    recs = [json.loads(l) for l in open(path) if l.strip()]
    ds = next((r['dataset'] for r in reversed(recs) if r['kind'] == 'acit_config'), 'ToN_IoT')
    tag = {'ToN_IoT': 'ton', 'EdgeIIoTset': 'edge', 'CICIoT2023': 'cic'}.get(ds, ds.lower())
    recs = [r for r in recs if r.get('dataset', ds) == ds]
    T = pd.DataFrame([r for r in recs if r['kind'] == 'acit_test'])
    mac, summ, md = {}, {'dataset': ds}, [f'# ACIT reviewer analyses: {ds}\n']

    def put(k, v, fmt='{:.3f}'):
        if isinstance(v, (float, np.floating)):
            mac[f'{tag}.{k}'] = ('$' + fmt.format(v) + '$') if np.isfinite(v) else 'n/a'
        else:
            mac[f'{tag}.{k}'] = fmt.format(v)
    if len(T):
        T = T.drop_duplicates(['seed', 'arm', 'task', 'cond'], keep='last')
        md.append('| cell | cond | macro-F1 | ECE | Brier | NLL | compression | FPR | FNR |\n|---|---|---|---|---|---|---|---|---|')
        for (arm, task), g in T.groupby(['arm', 'task']):
            ct = CELL_TAG.get((arm, task), f'{arm}{task}')
            for cond, h in g.groupby('cond'):
                for m in ('macro_f1', 'ece', 'brier', 'nll', 'compression', 'fpr', 'fnr', 'train_f1_at_best'):
                    if m in h and h[m].notna().any():
                        put(f'{ct}.{cond}.{m}', float(h[m].mean())); put(f'{ct}.{cond}.{m}.sd', float(h[m].std(ddof=1)))
                md.append(f"| {arm}/{task} | {cond} | {h.macro_f1.mean():.3f}±{h.macro_f1.std(ddof=1):.3f} | {h.ece.mean():.4f} | "
                          f"{h.brier.mean():.4f} | {h.nll.mean():.3f} | {h.compression.mean():.3f} | "
                          f"{h.fpr.mean() if 'fpr' in h and h.fpr.notna().any() else float('nan'):.3f} | "
                          f"{h.fnr.mean() if 'fnr' in h and h.fnr.notna().any() else float('nan'):.3f} |")
            p = g.pivot(index='seed', columns='cond', values='macro_f1').dropna()
            if {'none', 'slog'} <= set(p.columns) and len(p) > 1:
                e = paired_effect(p['none'].values, p['slog'].values)
                summ[f'{arm}/{task}/effect'] = e
                for k in ('mean_diff', 'ci_lo', 'ci_hi', 'd_z', 'r_rb', 'wilcoxon_p', 'share_positive'):
                    put(f'{ct}.eff.{k}', e[k], '{:.1f}' if k == 'd_z' else '{:.3f}')
                for m in ('ece', 'brier', 'nll'):
                    q = g.pivot(index='seed', columns='cond', values=m).dropna()
                    if {'none', 'slog'} <= set(q.columns) and len(q) > 1:
                        put(f'{ct}.eff.{m}.diff', float((q['slog'] - q['none']).mean()), '{:.4f}')
            if task == 'binary' and 'benign_recall_by_stratum' in g:
                for cond, h in g.groupby('cond'):
                    rows = [x for x in h.benign_recall_by_stratum if isinstance(x, dict)]
                    for s in (rows[0].keys() if rows else []):
                        vals = [x[s]['recall'] for x in rows if x[s]['recall'] is not None]
                        ns = [x[s]['n'] for x in rows]
                        if vals:
                            put(f'{ct}.{cond}.rec.{s}', float(np.mean(vals))); put(f'{ct}.{cond}.n.{s}', float(np.mean(ns)), '{:.0f}')
        # agreement of this re-run with the published none/SLOG means (Table 3 of the paper; ToN_IoT only)
        PAPER = {('stdbin', 'none'): .898, ('stdbin', 'slog'): .773, ('stdmul', 'none'): .451, ('stdmul', 'slog'): .706,
                 ('ddbin', 'none'): .762, ('ddbin', 'slog'): .932, ('ddmul', 'none'): .340, ('ddmul', 'slog'): .684}
        if ds == 'ToN_IoT':
            dev = [abs(T[(T.arm == a) & (T.task == t) & (T.cond == c)].macro_f1.mean() - v)
                   for (a, t), ct in CELL_TAG.items() for (ct2, c), v in PAPER.items() if ct2 == ct
                   and len(T[(T.arm == a) & (T.task == t) & (T.cond == c)])]
            if dev:
                put('rerun_maxdev', float(max(dev)))
        # compression vs test macro-F1 (descriptive)
        if T.compression.notna().sum() > 3:
            for (arm, task), g in T.groupby(['arm', 'task']):
                rho = spearmanr(g.compression, g.macro_f1).correlation
                put(f'{CELL_TAG.get((arm, task))}.rho_compression', float(rho), '{:.2f}')
    A = [r for r in recs if r['kind'] == 'acit_neardup_audit']
    if A:
        for d, s in A[-1]['by_delta'].items():
            dk = str(d).replace('.', 'p')
            for k, v in s.items():
                if v is not None:
                    put(f'near.{dk}.{k}', float(v))
        summ['neardup'] = A[-1]['by_delta']
    S = [r for r in recs if r['kind'] == 'acit_shap']
    if S:
        for (arm, task) in {(r['arm'], r['task']) for r in S}:
            ct = CELL_TAG.get((arm, task))
            imp = {}
            for cond in ('none', 'slog'):
                rs = [r for r in S if r['arm'] == arm and r['task'] == task and r['cond'] == cond]
                if rs:
                    df = pd.DataFrame([dict(zip(r['fields'], r['mean_abs_phi'])) for r in rs]).mean()
                    imp[cond] = df
                    vol = [f for f in VOLUME if f in df.index]
                    put(f'{ct}.{cond}.shap_volume_share', float(df[vol].sum() / df.sum()) if df.sum() > 0 else float('nan'))
                    put(f'{ct}.{cond}.shap_top', str(df.idxmax()).replace('_', '\\_'), '{}')
            if len(imp) == 2:
                j = imp['none'].index.intersection(imp['slog'].index)
                put(f'{ct}.shap_rho', float(spearmanr(imp['none'][j], imp['slog'][j]).correlation), '{:.2f}')
                pd.DataFrame(imp).to_csv(os.path.join(out_dir, f'shap_{ct}.csv'))
    TD = pd.DataFrame([r for r in recs if r['kind'] == 'acit_tabdl'])
    if len(TD):
        md.append('\n| model | cell | none | slog | diff |\n|---|---|---|---|---|')
        for (m, arm, task), g in TD.groupby(['model', 'arm', 'task']):
            ct = CELL_TAG.get((arm, task))
            p = g.pivot(index='seed', columns='cond', values='macro_f1')
            for cond in p.columns:
                put(f'tab.{m}.{ct}.{cond}', float(p[cond].mean()))
            if {'none', 'slog'} <= set(p.columns):
                dd = (p['slog'] - p['none']).dropna()
                put(f'tab.{m}.{ct}.diff', float(dd.mean()))
                md.append(f"| {m} | {arm}/{task} | {p['none'].mean():.3f} | {p['slog'].mean():.3f} | {dd.mean():+.3f} |")
    with open(os.path.join(out_dir, f'macros_{tag}.tex'), 'w') as f:
        f.write(f'% generated by acit_reviewer_runs.py from {os.path.basename(path)} ({ds})\n')
        for k in sorted(mac):
            f.write('\\expandafter\\def\\csname acit@%s\\endcsname{%s}\n' % (k, mac[k]))
    json.dump(summ, open(os.path.join(out_dir, f'summary_{tag}.json'), 'w'), indent=1, default=str)
    open(os.path.join(out_dir, f'tables_{tag}.md'), 'w').write('\n'.join(md) + '\n')
    R.log(f'wrote macros_{tag}.tex ({len(mac)} values), summary_{tag}.json, tables_{tag}.md')


if __name__ == '__main__':
    if len(sys.argv) >= 2 and sys.argv[1] == 'summarise':
        summarise(sys.argv[2] if len(sys.argv) > 2 else os.path.join(ACIT_OUT, 'records.jsonl'), ACIT_OUT)
    else:
        main()
