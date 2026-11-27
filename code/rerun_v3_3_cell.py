# ============================================================================
#  Paper 3 -- follow-up experiments requested by the reviewers (Kaggle, 1 cell)
#  v3: corrected version of rerun_v2_cell.py (fixes every point in notes.md)
#
#  Protocol (fixed in advance, nothing below looks at the test set to choose):
#   E1  Splits.
#       ToN_IoT     : the FULL stream is sorted by a validated timestamp and cut
#                     60/20/20 (no timestamp is shared by two partitions). Rows
#                     without a parsable timestamp are DROPPED and counted.
#       others      : class-stratified random 60/20/20, a new split per seed.
#       Caps are applied to TRAIN only. Validation/test keep their natural
#       class mix, subsampled proportionally (with a small per-class floor so
#       rare classes are not lost; the floor is logged).
#   E2  Model selection on VALIDATION only. Every (architecture, lr) is trained
#       with early stopping on validation macro-F1. Per seed, the lr of each
#       architecture and the final (architecture, lr) are chosen on validation.
#       The test set is touched only after selection, by the selected models.
#       No test metric is computed inside the training loop.
#   E3  Per-class precision/recall/F1/support, confusion matrices, explicit
#       handling of classes that are missing from train (reported, and a
#       "seen classes" macro-F1 is logged next to the primary one).
#   E4  Duplicates are audited on the FULL raw data before any sampling.
#       Duplicate = identical raw values in every modelled feature column.
#       Conflicting labels are counted separately for the binary and the
#       multiclass task, and resolved by a declared policy (CONFLICT_POLICY).
#       In the group_dedup arm each duplicate group is one row and the whole
#       group lives in exactly one partition (time: earliest occurrence).
#   E5  Latency (warm-up, many repeats, median/p95, standardisation included,
#       single thread, measured in the parent process without contention) and
#       weight memory (weights+biases only, fp32 -- NOT total runtime memory).
#   E6  Statistics: t-CIs over seeds, bootstrap CI over test rows, paired
#       Wilcoxon + Holm, Friedman/Kendall's W across architectures (on
#       validation), cross-dataset ranking stability and transfer regret.
#
#  Usage on Kaggle: set DATASET and ROOT (or the P3_* env vars), Run All.
#  Output: /kaggle/working/rerun_v3_<dataset>.jsonl  (+ _summary.json)
#  Cross-dataset analysis after the three runs (any machine):
#       P3_ANALYSE=a.jsonl,b.jsonl,c.jsonl python rerun_v3_cell.py
# ============================================================================
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import json, time, re, math, warnings
import multiprocessing as mp
import numpy as np, pandas as pd
from pandas.api.types import union_categoricals, is_numeric_dtype, is_bool_dtype
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support, confusion_matrix
from threadpoolctl import threadpool_limits, threadpool_info
# In a notebook numpy may already be imported before the env vars above are set, in which case
# they have no effect and every worker spawns one BLAS thread per CPU (massive oversubscription).
# threadpool_limits works on already-loaded BLAS libraries.
threadpool_limits(1)

warnings.filterwarnings('ignore', category=pd.errors.DtypeWarning)

DATASET = os.environ.get('P3_DATASET', 'ToN_IoT')        # 'ToN_IoT' | 'CICIoT2023' | 'EdgeIIoTset'
ROOT = os.environ.get('P3_ROOT', '/kaggle/input/datasets/amenmanai/ton-iott')
OUT = os.environ.get('P3_OUT', f'/kaggle/working/rerun_v3_{DATASET.lower()}.jsonl')
ANALYSE = os.environ.get('P3_ANALYSE', '')               # comma-separated jsonl files -> analysis only
SEEDS = int(os.environ.get('P3_SEEDS', 10))
ARCHS = [(1, 50), (2, 50), (4, 50), (6, 50), (4, 10), (2, 20)]     # covers the contrasts of the paper
# Optimiser: 'sgd' (plain SGD, as in the logged runs) or 'adam'. Numeric transform: 'none' or 'slog'
# (sign(x)*log1p(|x|), fit-free so it cannot leak; tames heavy-tailed fields such as tcp.ack_raw ~4e9).
OPTIMISER = os.environ.get('P3_OPT', 'sgd')
NUM_TRANSFORM = os.environ.get('P3_TRANSFORM', 'slog')
assert OPTIMISER in ('sgd', 'adam') and NUM_TRANSFORM in ('none', 'slog')
_default_lrs = '0.01,0.05,0.1' if OPTIMISER == 'sgd' else '0.0003,0.001,0.003'
LRS = [float(x) for x in os.environ.get('P3_LRS', _default_lrs).split(',')]
MAX_EPOCHS = int(os.environ.get('P3_EPOCHS', 40)); MIN_EPOCHS = 5; PATIENCE = 5; BS = 256
TRAIN_CAP_BENIGN, TRAIN_CAP_ATTACK = 100000, 20000
EVAL_MAX = int(os.environ.get('P3_EVAL_MAX', 150000))     # per validation/test partition (<=0: no subsampling)
EVAL_MIN_PER_CLASS = int(os.environ.get('P3_EVAL_FLOOR', 500))
SPLIT = (0.6, 0.2, 0.2)
CODE_VERSION = 'v3.3-slog'
CONFLICT_POLICY = os.environ.get('P3_CONFLICT', 'drop')  # 'drop' conflicting groups | 'majority' label (ties dropped)
TEST_EVAL = os.environ.get('P3_TEST_EVAL', 'per_arch')   # 'per_arch' (needed for transfer analysis) | 'selected_only'
MAX_CAT, TOP_CAT = 50, 15                                # categorical: max train cardinality, one-hot vocabulary
MON_N = 20000                                            # fixed random train sample for the learning curve
BOOT = 200
CHUNK = 500000
MAX_FILES = int(os.environ.get('P3_MAX_FILES', 0))       # 0 = all files (use >0 only for quick trials)
EXTRA_DROP = [c.strip().lower() for c in os.environ.get('P3_EXTRA_DROP', '').split(',') if c.strip()]
def _usable_cpus():
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 2
    try:                                                   # cgroup CPU quota (containers report host CPUs)
        q, per = open('/sys/fs/cgroup/cpu.max').read().split()[:2]
        if q != 'max':
            n = min(n, max(1, int(int(q) / int(per))))
    except Exception:
        pass
    return max(1, n)


NJOBS = int(os.environ.get('P3_JOBS', _usable_cpus()))
PLACEHOLDERS = {'', '-', 'nan', 'none', 'null', 'nat'}
BENIGN_NAMES = {'normal', 'benign', 'benigntraffic'}

# Exact column names (case-insensitive) per dataset. Every dropped column has a reason
# that goes into the output file. Substring matching (v2) is NOT used any more: in v2
# 'ip','src','dst','port','ack','id' silently removed src_bytes, dst_pkts, src_ip_bytes,
# ack_count, ack_flag_number, IPv, transport-related columns, etc.
SCHEMAS = {
    'ToN_IoT': dict(
        file_re=r'^network_dataset.*\.csv$', type_col='type', label_col='label', time_col='ts',
        drop={'src_ip': 'host identifier (would let the model memorise hosts)',
              'dst_ip': 'host identifier (would let the model memorise hosts)',
              'src_port': 'ephemeral endpoint identifier',
              'dst_port': 'endpoint identifier (kept out for consistency with the logged runs)'}),
    'CICIoT2023': dict(
        file_re=r'\.csv$', type_col='label', label_col=None, time_col=None,
        drop={}),                                  # flow statistics only; no identifiers in the public CSVs
    'EdgeIIoTset': dict(
        file_re=r'^dnn-edgeiiot-dataset\.csv$', type_col='attack_type', label_col='attack_label', time_col=None,
        # list recommended by the dataset authors (Ferrag et al., 2022) for the DNN/ML subsets
        drop={'frame.time': 'capture time (no reliable ordering across the merged file)',
              'ip.src_host': 'host identifier', 'ip.dst_host': 'host identifier',
              'arp.src.proto_ipv4': 'host identifier', 'arp.dst.proto_ipv4': 'host identifier',
              'http.file_data': 'raw payload text', 'http.request.full_uri': 'raw payload text',
              'icmp.transmit_timestamp': 'timestamp', 'http.request.uri.query': 'raw payload text',
              'tcp.options': 'raw payload bytes', 'tcp.payload': 'raw payload bytes',
              'tcp.srcport': 'endpoint identifier', 'tcp.dstport': 'endpoint identifier',
              'udp.port': 'endpoint identifier', 'mqtt.msg': 'raw payload text'}),
}
SCH = SCHEMAS[DATASET]
# Split of the standard arm:
#   'class_time'  : every class is sorted by its own timestamps and cut 60/20/20 (earlier events of an
#                   attack train, later events of the same attack test). Default for ToN_IoT, because the
#                   capture ran attack scenarios on different days: a GLOBAL time cut puts
#                   scanning/dos/ddos/injection only in train and password/xss/backdoor/ransomware/mitm
#                   only in test, which makes the multiclass task impossible by construction.
#   'global_time' : one 60/20/20 cut of the whole stream (unseen-attack-type / temporal-shift experiment;
#                   meaningful for the binary task only -> run it with P3_TASKS=binary).
#   'stratified'  : class-stratified random 60/20/20 (datasets without a usable time column).
SPLIT_MODE = os.environ.get('P3_SPLIT', 'class_time' if SCH['time_col'] else 'stratified')
assert SPLIT_MODE in ('class_time', 'global_time', 'stratified'), SPLIT_MODE
assert SPLIT_MODE == 'stratified' or SCH['time_col'], 'time-based split needs a time column'
STD_SPLIT = {'class_time': 'per_class_time_60_20_20', 'global_time': 'global_time_60_20_20',
             'stratified': 'stratified_random_60_20_20'}[SPLIT_MODE]
TASKS = tuple(t.strip() for t in os.environ.get('P3_TASKS', 'binary,multiclass').split(',') if t.strip())
assert set(TASKS) <= {'binary', 'multiclass'} and TASKS, TASKS
if 'P3_OUT' not in os.environ and SPLIT_MODE != 'stratified':
    OUT = f'/kaggle/working/rerun_v3_{DATASET.lower()}_{SPLIT_MODE}.jsonl'


def jdump(o):
    def conv(x):
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, (np.floating,)): return None if not np.isfinite(x) else float(x)
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, (np.bool_,)): return bool(x)
        return str(x)
    return json.dumps(o, default=conv)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def natural_key(p):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', os.path.basename(p))]


def csv_files():
    pat = re.compile(SCH['file_re'], re.I)
    out, seen = [], {}
    for r, _, fs in os.walk(ROOT):
        for f in fs:
            if pat.search(f):
                if f.lower() in seen:                       # same file mirrored in two folders
                    log('WARNING duplicate file name ignored:', os.path.join(r, f), '(kept', seen[f.lower()], ')')
                    continue
                seen[f.lower()] = os.path.join(r, f); out.append(os.path.join(r, f))
    out = sorted(out, key=natural_key)                       # natural order: 1,2,...,10,...,23
    if MAX_FILES:
        out = out[:MAX_FILES]
    if not out:
        raise FileNotFoundError(f'no CSV matching {SCH["file_re"]} under {ROOT}')
    return out


def header_map(fp):
    return {c.strip().lower(): c for c in pd.read_csv(fp, nrows=0).columns}


def is_benign(name):
    return str(name).strip().lower() in BENIGN_NAMES


# ---------------------------------------------------------------- E1/E3: time parsing
def parse_time(s):
    """Return (seconds since epoch as float64 with NaN for unparsable, description)."""
    num = pd.to_numeric(s, errors='coerce')
    if num.notna().mean() >= 0.5:
        v = num.to_numpy(dtype=np.float64, na_value=np.nan)
        fin = np.isfinite(v)
        med = float(np.median(np.abs(v[fin]))) if fin.any() else 0.0
        div = 1e9 if med > 1e17 else 1e6 if med > 1e14 else 1e3 if med > 1e11 else 1.0
        unit = {1e9: 'ns', 1e6: 'us', 1e3: 'ms', 1.0: 's'}[div]
        v = v / div
        v[(v < 0) | (v > 4.1e9)] = np.nan                   # outside 1970..2100: not a valid epoch
        return v, f'numeric epoch ({unit})'
    dt = pd.to_datetime(s, errors='coerce', utc=True)
    v = (dt - pd.Timestamp(0, tz='UTC')).dt.total_seconds().to_numpy(dtype=np.float64, na_value=np.nan)
    return v, 'datetime string'


def iso(t):
    return None if t is None or not np.isfinite(t) else pd.Timestamp(t, unit='s', tz='UTC').isoformat()


# ---------------------------------------------------------------- pass 1: full-data index
NAN_HASH = pd.util.hash_array(np.array(['nan'], dtype=object))[0]


def col_hash_and_stats(s):
    """Per-element hash of a raw column (numeric value if parsable, else stripped text)
    + (non-missing count, numeric-parsable count) used to decide the column type."""
    if is_numeric_dtype(s) or is_bool_dtype(s):
        v = s.to_numpy(dtype=np.float64, na_value=np.nan) + 0.0          # +0.0 maps -0.0 to 0.0
        isn = np.isnan(v)
        h = pd.util.hash_array(np.where(isn, 0.0, v))
        h[isn] = NAN_HASH
        return h, int((~isn).sum()), int((~isn).sum())
    st = s.astype(str).str.strip()
    num = pd.to_numeric(st, errors='coerce').to_numpy(dtype=np.float64, na_value=np.nan) + 0.0
    isn = np.isnan(num)
    h = pd.util.hash_array(np.where(isn, 0.0, num))
    if isn.any():
        h[isn] = pd.util.hash_array(st.to_numpy(dtype=object)[isn])
    miss = st.str.lower().isin(PLACEHOLDERS).to_numpy()
    return h, int((~miss).sum()), int((~isn & ~miss).sum())


def pass1(files):
    hms = [header_map(f) for f in files]
    common = set.intersection(*[set(h) for h in hms])
    tcol, lcol, ycol = SCH['time_col'], SCH['label_col'], SCH['type_col']
    targets = [c for c in (ycol, lcol, tcol) if c]
    for c in targets:
        if c not in common:
            raise KeyError(f'column {c!r} missing in some file; columns: {sorted(common)[:60]}')
    drop = {c: r for c, r in SCH['drop'].items() if c in common}
    drop.update({c: 'user EXTRA_DROP' for c in EXTRA_DROP if c in common})
    drop_missing = sorted(set(SCH['drop']) - common)
    feats = [c for c in hms[0] if c in common and c not in targets and c not in drop]
    not_common = sorted(set().union(*[set(h) for h in hms]) - common)
    log(f'{len(files)} files, {len(feats)} candidate features, dropped {sorted(drop)}')
    if drop_missing:
        log('WARNING drop-list columns not found (check names):', drop_missing)

    type_id, keys, types, times, labs, chunk_lens = {}, [], [], [], [], []
    nonmiss = np.zeros(len(feats), np.int64); numok = np.zeros(len(feats), np.int64)
    tdesc = set()
    for fi, fp in enumerate(files):
        hm = hms[fi]
        use = [hm[c] for c in feats + targets]
        for ch in pd.read_csv(fp, usecols=use, chunksize=CHUNK, low_memory=False):
            ch.columns = [c.strip().lower() for c in ch.columns]
            hs = []
            for j, c in enumerate(feats):
                h, nm, nk = col_hash_and_stats(ch[c]); hs.append(h); nonmiss[j] += nm; numok[j] += nk
            keys.append(pd.util.hash_pandas_object(pd.DataFrame(np.column_stack(hs)), index=False).to_numpy())
            tv = ch[ycol].astype(str).str.strip().to_numpy(dtype=object)
            u, inv = np.unique(tv, return_inverse=True)
            types.append(np.array([type_id.setdefault(x, len(type_id)) for x in u], np.int32)[inv.ravel()])
            if tcol:
                t, d = parse_time(ch[tcol]); times.append(t); tdesc.add(d)
            if lcol:
                labs.append(pd.to_numeric(ch[lcol], errors='coerce').to_numpy(dtype=np.float64, na_value=np.nan))
            chunk_lens.append(len(ch))
        log(f'pass1 {fi + 1}/{len(files)} {os.path.basename(fp)} rows so far {sum(chunk_lens):,}')

    names = np.array(sorted(type_id, key=type_id.get), dtype=object)
    ty = np.concatenate(types)
    ybin = np.array([0 if is_benign(n) else 1 for n in names], np.int8)[ty]
    t = np.concatenate(times) if tcol else None
    valid = np.isfinite(t) if tcol else np.ones(len(ty), bool)
    numeric = [(numok[j] >= 0.95 * nonmiss[j]) and nonmiss[j] > 0 for j in range(len(feats))]
    allmiss = [c for j, c in enumerate(feats) if nonmiss[j] == 0]
    schema = dict(features_numeric=[c for j, c in enumerate(feats) if numeric[j] and c not in allmiss],
                  features_categorical=[c for j, c in enumerate(feats) if not numeric[j] and c not in allmiss],
                  features_all_missing=allmiss, dropped=drop, drop_list_not_found=drop_missing,
                  columns_not_in_every_file=not_common, targets=targets, time_parse=sorted(tdesc))
    lab_audit = None
    if lcol:
        lab = np.concatenate(labs)
        ok = np.isfinite(lab)
        lab_audit = dict(rows_label_unparsable=int((~ok).sum()),
                         rows_label_vs_type_mismatch=int((lab[ok] != ybin[ok]).sum()))
    return dict(feats=feats, numeric=numeric, schema=schema, names=names, type=ty, ybin=ybin, t=t,
                valid=valid, key=np.concatenate(keys), chunk_lens=chunk_lens, lab_audit=lab_audit, hms=hms)


# ---------------------------------------------------------------- E4: duplicate groups (full data)
def build_groups(I):
    v = np.where(I['valid'])[0]                                   # global row ids that are usable
    if SCH['time_col']:
        order = v[np.argsort(I['t'][v], kind='stable')]           # ties keep file/row order
    else:
        order = v
    gcode_v, _ = pd.factorize(I['key'][v])
    gcode = np.full(len(I['key']), -1, np.int64); gcode[v] = gcode_v
    G = int(gcode_v.max()) + 1
    nT = len(I['names'])
    ty, yb = I['type'][v].astype(np.int64), I['ybin'][v].astype(np.int64)
    size = np.bincount(gcode_v, minlength=G)

    pair = gcode_v * nT + ty
    up, cnt = np.unique(pair, return_counts=True)
    grp, tco = up // nT, up % nT
    o = np.lexsort((tco, -cnt, grp)); grp, tco, cnt = grp[o], tco[o], cnt[o]
    first = np.r_[0, np.where(np.diff(grp))[0] + 1]
    type_major = tco[first]
    n_types = np.bincount(grp, minlength=G)
    conf_multi = n_types > 1
    nxt = np.minimum(first + 1, len(grp) - 1)
    tie_multi = conf_multi & (grp[nxt] == grp[first]) & (cnt[nxt] == cnt[first])

    sb = np.bincount(gcode_v, weights=yb, minlength=G)
    conf_bin = (sb > 0) & (sb < size)
    bin_major = (2 * sb > size).astype(np.int8)
    tie_bin = 2 * sb == size

    _, fi = np.unique(gcode[order], return_index=True)
    rep_gid = order[fi]                                           # earliest occurrence of every group

    in_dup = size[gcode_v] > 1
    per_class = {}
    for c in range(nT):
        m = ty == c
        if m.any():
            per_class[str(I['names'][c])] = dict(rows=int(m.sum()), dup_row_frac=float(in_dup[m].mean()),
                                                 conflict_multi_row_frac=float(conf_multi[gcode_v[m]].mean()),
                                                 conflict_bin_row_frac=float(conf_bin[gcode_v[m]].mean()))
    audit = dict(kind='audit_full_data', dataset=DATASET, rows_raw=int(len(I['key'])), rows_valid=int(len(v)),
                 rows_dropped_no_time=int(len(I['key']) - len(v)), groups=G,
                 dup_row_frac=float(in_dup.mean()), redundancy_frac=float(1 - G / len(v)),
                 groups_conflict_multi=int(conf_multi.sum()), rows_conflict_multi=int(size[conf_multi].sum()),
                 groups_conflict_binary=int(conf_bin.sum()), rows_conflict_binary=int(size[conf_bin].sum()),
                 groups_tie_multi=int(tie_multi.sum()), groups_tie_binary=int(tie_bin.sum()),
                 conflict_policy=CONFLICT_POLICY, per_class=per_class, label_audit=I['lab_audit'],
                 duplicate_definition='identical raw value (numeric if parsable, else stripped text) in every '
                                      'modelled feature column, computed on the full data before sampling')
    return dict(v=v, order=order, gcode=gcode, G=G, type_major=type_major, bin_major=bin_major,
                conf_multi=conf_multi, conf_bin=conf_bin, tie_multi=tie_multi, tie_bin=tie_bin,
                rep_gid=rep_gid, audit=audit)


# ---------------------------------------------------------------- E1: splits
def time_partition(I, GR):
    """60/20/20 cut of the time-sorted stream; boundaries moved so no timestamp spans two partitions."""
    order, t = GR['order'], I['t']
    ts = t[order]; n = len(order)
    a = int(np.searchsorted(ts, ts[int(SPLIT[0] * n)], 'left'))
    b = int(np.searchsorted(ts, ts[int((SPLIT[0] + SPLIT[1]) * n)], 'left'))
    part = np.full(len(t), -1, np.int8)
    part[order[:a]] = 0; part[order[a:b]] = 1; part[order[b:]] = 2
    bounds = {p: dict(rows=int(m.sum()), t_min=iso(ts[s].min()) if m.sum() else None,
                      t_max=iso(ts[s].max()) if m.sum() else None)
              for p, (s, m) in {'train': (slice(0, a), np.arange(n) < a),
                                'val': (slice(a, b), (np.arange(n) >= a) & (np.arange(n) < b)),
                                'test': (slice(b, n), np.arange(n) >= b)}.items()}
    return part, bounds


def class_time_partition(I, GR):
    """Per-class chronological 60/20/20: within each class the earliest 60% of its rows train, the next 20%
    validate, the last 20% test. Ties in time stay in one partition. Classes with <3 rows: as stratified."""
    order, t, ty = GR['order'], I['t'], I['type']
    part = np.full(len(t), -1, np.int8)
    to = ty[order]
    bounds = {}
    for c in np.unique(to):
        ix = order[to == c]                                   # already time-sorted
        ts = t[ix]; n = len(ix)
        if n < 3:
            part[ix[:1]] = 0; part[ix[1:]] = 2; continue
        a = int(np.searchsorted(ts, ts[int(SPLIT[0] * n)], 'left'))
        b = int(np.searchsorted(ts, ts[int((SPLIT[0] + SPLIT[1]) * n)], 'left'))
        a = max(a, 1); b = max(b, a + 1) if b < n else b      # keep train/val non-empty when possible
        part[ix[:a]] = 0; part[ix[a:b]] = 1; part[ix[b:]] = 2
        bounds[str(I['names'][c])] = {pn: dict(rows=int(hi - lo), t_min=iso(ts[lo]) if hi > lo else None,
                                               t_max=iso(ts[hi - 1]) if hi > lo else None)
                                      for pn, lo, hi in (('train', 0, a), ('val', a, b), ('test', b, n))}
    return part, bounds


def stratified_assign(y, rng):
    """Class-stratified 60/20/20. Classes with 1 row -> train; 2 rows -> train+test."""
    part = np.empty(len(y), np.int8)
    for c in np.unique(y):
        ix = np.where(y == c)[0]; rng.shuffle(ix); n = len(ix)
        if n == 1:
            part[ix] = 0; continue
        if n == 2:
            part[ix[0]] = 0; part[ix[1]] = 2; continue
        nv = max(1, int(round(SPLIT[1] * n))); nt = max(1, int(round(SPLIT[2] * n)))
        ntr = n - nv - nt
        part[ix[:ntr]] = 0; part[ix[ntr:ntr + nv]] = 1; part[ix[ntr + nv:]] = 2
    return part


def eval_subsample(ix, y, rng):
    if EVAL_MAX <= 0 or len(ix) <= EVAL_MAX:
        return ix
    frac = EVAL_MAX / len(ix); out = []
    for c in np.unique(y):
        jc = ix[y == c]
        q = min(len(jc), max(min(len(jc), EVAL_MIN_PER_CLASS), int(round(len(jc) * frac))))
        out.append(rng.choice(jc, q, replace=False))
    return np.concatenate(out)


def sample(gid, part, ytype, ybin, names, rng):
    keep = []
    tr = np.where(part == 0)[0]
    for c in np.unique(ytype[tr]):
        ix = tr[ytype[tr] == c]
        cap = TRAIN_CAP_BENIGN if is_benign(names[c]) else TRAIN_CAP_ATTACK
        keep.append(ix if len(ix) <= cap else rng.choice(ix, cap, replace=False))
    for p in (1, 2):
        ix = np.where(part == p)[0]
        if len(ix):
            keep.append(eval_subsample(ix, ytype[ix], rng))
    k = np.sort(np.concatenate(keep))
    return dict(gid=gid[k], part=part[k], ytype=ytype[k].astype(np.int64), ybin=ybin[k].astype(np.int64))


def counts(sel, names):
    out = {}
    for p, pn in enumerate(('train', 'val', 'test')):
        m = sel['part'] == p
        u, c = np.unique(sel['ytype'][m], return_counts=True)
        out[pn] = {str(names[a]): int(b) for a, b in zip(u, c)}
    return out


def build_selections(I, GR, seed, tpart):
    rng = np.random.default_rng(seed)
    names, v, gcode = I['names'], GR['v'], GR['gcode']
    sels, audit = {}, dict(kind='audit_split', dataset=DATASET, seed=seed)
    # standard arm: every row, row-level split
    part_v = tpart[v] if tpart is not None else stratified_assign(I['type'][v], rng)
    has_tr = np.bincount(gcode[v][part_v == 0], minlength=GR['G']) > 0
    audit['standard_full_split'] = dict(
        counts={pn: {str(names[a]): int(b) for a, b in zip(*np.unique(I['type'][v][part_v == p], return_counts=True))}
                for p, pn in enumerate(('train', 'val', 'test'))},
        val_rows_with_duplicate_in_train=float(has_tr[gcode[v][part_v == 1]].mean()) if (part_v == 1).any() else None,
        test_rows_with_duplicate_in_train=float(has_tr[gcode[v][part_v == 2]].mean()) if (part_v == 2).any() else None)
    s = sample(v, part_v, I['type'][v], I['ybin'][v], names, rng)
    for task in TASKS:
        sels[('standard', task)] = s                          # same rows for both tasks
    ks = I['key'][s['gid']]
    trk = set(ks[s['part'] == 0].tolist())
    audit['standard_sampled'] = dict(counts=counts(s, names),
                                     test_rows_with_duplicate_in_train_sample=float(np.mean([k in trk for k in ks[s['part'] == 2]])))
    # group_dedup arm: one row per duplicate group, whole group in one partition
    rep = GR['rep_gid']
    gpart = tpart[rep] if tpart is not None else stratified_assign(GR['type_major'], rng)
    for task in TASKS:
        if CONFLICT_POLICY == 'drop':
            ok = ~(GR['conf_bin'] if task == 'binary' else GR['conf_multi'])
        else:
            ok = ~(GR['tie_bin'] if task == 'binary' else GR['tie_multi'])
        s = sample(rep[ok], gpart[ok], GR['type_major'][ok], GR['bin_major'][ok], names, rng)
        sels[('group_dedup', task)] = s
        audit[f'group_dedup_{task}'] = dict(groups_removed_by_conflict_policy=int((~ok).sum()), counts=counts(s, names))
    for key, s in sels.items():
        c = counts(s, names)
        audit.setdefault('classes_missing_from_train', {})['/'.join(key)] = sorted(
            (set(c['val']) | set(c['test'])) - set(c['train']))
    return sels, audit


# ---------------------------------------------------------------- pass 2: features of the needed rows only
def pass2(files, I, need):
    feats, numeric = I['feats'], I['numeric']
    allmiss = set(I['schema']['features_all_missing'])
    ncols = [c for j, c in enumerate(feats) if numeric[j] and c not in allmiss]
    ccols = [c for j, c in enumerate(feats) if not numeric[j] and c not in allmiss]
    gids, nums, cats = [], [], {c: [] for c in ccols}
    off, ci = 0, 0
    for fi, fp in enumerate(files):
        hm = I['hms'][fi]
        for ch in pd.read_csv(fp, usecols=[hm[c] for c in ncols + ccols], chunksize=CHUNK, low_memory=False):
            ch.columns = [c.strip().lower() for c in ch.columns]
            assert len(ch) == I['chunk_lens'][ci], 'file changed between passes'
            lo, hi = np.searchsorted(need, [off, off + len(ch)])
            loc = need[lo:hi] - off
            if len(loc):
                sub = ch.iloc[loc]
                gids.append(need[lo:hi])
                nums.append(np.column_stack([pd.to_numeric(sub[c], errors='coerce').to_numpy(dtype=np.float32, na_value=np.nan)
                                             for c in ncols]) if ncols else np.zeros((len(loc), 0), np.float32))
                for c in ccols:
                    st = sub[c].astype(str).str.strip()
                    st = st.where(~st.str.lower().isin(PLACEHOLDERS), '<missing>')
                    cats[c].append(pd.Categorical(st.to_numpy(dtype=object)))
            off += len(ch); ci += 1
        log(f'pass2 {fi + 1}/{len(files)} kept {sum(len(g) for g in gids):,} rows')
    cat_codes, cat_vocab = [], []
    for c in ccols:
        u = union_categoricals(cats[c]); cat_codes.append(u.codes.astype(np.int32)); cat_vocab.append(np.asarray(u.categories, dtype=object))
    return dict(gid=np.concatenate(gids), num=np.vstack(nums), num_cols=ncols,
                cat=np.column_stack(cat_codes) if ccols else np.zeros((sum(map(len, gids)), 0), np.int32),
                cat_cols=ccols, cat_vocab=cat_vocab)


def featurise(RAW, sel):
    """Encoding fitted on TRAIN rows only; unseen categories go to an explicit <other> column."""
    pos = np.searchsorted(RAW['gid'], sel['gid'])
    assert np.array_equal(RAW['gid'][pos], sel['gid'])
    tr = sel['part'] == 0
    blocks, names, info = [], [], dict(nan_indicator=[], high_cardinality_excluded=[], constant_in_train=[])
    A = RAW['num'][pos]
    if A.shape[1]:
        nan = np.isnan(A)
        for j in np.where(nan[tr].any(0))[0]:
            blocks.append(nan[:, j:j + 1].astype(np.float32)); names.append(RAW['num_cols'][j] + '_missing')
            info['nan_indicator'].append(RAW['num_cols'][j])
        A = np.where(nan, 0, A)
        if NUM_TRANSFORM == 'slog':
            A = np.sign(A) * np.log1p(np.abs(A))
        blocks.append(A.astype(np.float32)); names += RAW['num_cols']
    for j, c in enumerate(RAW['cat_cols']):
        codes = RAW['cat'][pos, j]
        u, cnt = np.unique(codes[tr], return_counts=True)
        if len(u) > MAX_CAT:
            info['high_cardinality_excluded'].append(f'{c} ({len(u)} train values)'); continue
        top = u[np.argsort(-cnt, kind='stable')][:TOP_CAT]
        blocks.append((codes[:, None] == top[None, :]).astype(np.float32))
        blocks.append((~np.isin(codes, top)).astype(np.float32)[:, None])
        names += [f'{c}={RAW["cat_vocab"][j][k]}' for k in top] + [f'{c}=<other>']
    X = np.hstack(blocks)
    const = X[tr].std(0) < 1e-12
    info['constant_in_train'] = [n for n, k in zip(names, const) if k]
    return X[:, ~const], [n for n, k in zip(names, const) if not k], info


# ---------------------------------------------------------------- model
def forward(a, W, b):
    for i in range(len(W) - 1):
        a = np.maximum(a @ W[i] + b[i], 0)
    return a @ W[-1] + b[-1]


def predict(Xn, ix, W, b, classes):
    out = [forward(Xn[ix[s:s + 20000]], W, b).argmax(1) for s in range(0, len(ix), 20000)]
    return classes[np.concatenate(out)] if out else np.array([], classes.dtype)


def train_search(Xn, y, part, L, N, lr, seed):
    """Train on TRAIN, early-stop on VALIDATION macro-F1. Never reads the test rows."""
    t0 = time.time()
    rng = np.random.default_rng(1000 + seed)                 # same init for every lr of an architecture
    tr = np.where(part == 0)[0]; va = np.where(part == 1)[0]
    mon = np.sort(np.random.default_rng(7 + seed).choice(tr, min(MON_N, len(tr)), replace=False))
    classes = np.unique(y[tr]); C = len(classes)
    yt = np.searchsorted(classes, y[tr])
    dims = [Xn.shape[1]] + [N] * L + [C]
    W = [rng.normal(0, np.sqrt(2 / dims[i]), (dims[i], dims[i + 1])).astype(np.float32) for i in range(len(dims) - 1)]
    b = [np.zeros(dims[i + 1], np.float32) for i in range(len(dims) - 1)]
    curve, best, best_ep, bad, snap, f12 = [], -1.0, 0, 0, None, None
    if OPTIMISER == 'adam':
        mW = [np.zeros_like(w) for w in W]; vW = [np.zeros_like(w) for w in W]
        mb = [np.zeros_like(x) for x in b]; vb = [np.zeros_like(x) for x in b]
        b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
    idx = np.arange(len(tr)); ep = 0
    for ep in range(1, MAX_EPOCHS + 1):
        rng.shuffle(idx); loss, nb = 0.0, 0
        for s in range(0, len(idx), BS):
            jb = tr[idx[s:s + BS]]; yb = yt[idx[s:s + BS]]
            a = [Xn[jb]]
            for i in range(len(W) - 1):
                a.append(np.maximum(a[-1] @ W[i] + b[i], 0))
            z = a[-1] @ W[-1] + b[-1]; z -= z.max(1, keepdims=True)
            p = np.exp(z); p /= p.sum(1, keepdims=True)
            loss += float(-np.log(p[np.arange(len(jb)), yb] + 1e-12).mean()); nb += 1
            g = p; g[np.arange(len(jb)), yb] -= 1; g /= len(jb)
            if OPTIMISER == 'adam':
                step += 1; c1 = 1 - b1 ** step; c2 = 1 - b2 ** step
            for i in range(len(W) - 1, -1, -1):
                gW = a[i].T @ g; gb = g.sum(0)
                if i > 0:
                    g = (g @ W[i].T) * (a[i] > 0)
                if OPTIMISER == 'adam':
                    mW[i] = b1 * mW[i] + (1 - b1) * gW; vW[i] = b2 * vW[i] + (1 - b2) * gW * gW
                    mb[i] = b1 * mb[i] + (1 - b1) * gb; vb[i] = b2 * vb[i] + (1 - b2) * gb * gb
                    W[i] -= lr * (mW[i] / c1) / (np.sqrt(vW[i] / c2) + eps)
                    b[i] -= lr * (mb[i] / c1) / (np.sqrt(vb[i] / c2) + eps)
                else:
                    W[i] -= lr * gW; b[i] -= lr * gb
        if not all(np.isfinite(w).all() for w in W):          # diverged (large lr): stop, keep best snapshot
            curve.append((ep, None, None, None)); break
        f_tr = f1_score(y[mon], predict(Xn, mon, W, b, classes), average='macro', zero_division=0)
        f_va = f1_score(y[va], predict(Xn, va, W, b, classes), average='macro', zero_division=0)
        curve.append((ep, float(f_tr), float(f_va), loss / max(nb, 1)))
        if ep == 12:
            f12 = float(f_va)                                 # VALIDATION, for comparison with the 12-epoch runs
        if f_va > best + 1e-4:
            best, best_ep, bad = float(f_va), ep, 0
            snap = ([w.copy() for w in W], [x.copy() for x in b])
        else:
            bad += 1
            if bad >= PATIENCE and ep >= MIN_EPOCHS:
                break
    if snap is None:
        snap = ([w.copy() for w in W], [x.copy() for x in b])
    return dict(val_macro_f1=best, best_epoch=best_ep, stopped_epoch=ep, val_macro_f1_epoch12=f12,
                curve=curve, train_classes=classes, weights=snap,
                params=int(sum(w.size for w in W) + sum(x.size for x in b)), train_seconds=time.time() - t0)


DATA = {}


def _init_worker():
    threadpool_limits(1)


def search_worker(job):
    arm, task, L, N, lr, seed = job
    D = DATA[(arm, task)]
    r = train_search(D['Xn'], D['y'], D['part'], L, N, lr, seed)
    r.update(arm=arm, task=task, layers=L, width=N, lr=lr, seed=seed)
    return r


# ---------------------------------------------------------------- evaluation (after selection)
def macro_f1_fast(yt, yp, labels):
    K = len(labels)
    ti = np.searchsorted(labels, yt)
    pi = np.searchsorted(labels, yp); pi = np.where((pi < K) & (labels[np.minimum(pi, K - 1)] == yp), pi, K)
    cm = np.bincount(ti * (K + 1) + pi, minlength=K * (K + 1)).reshape(K, K + 1)
    tp = np.diag(cm[:, :K]).astype(float); fp = cm[:, :K].sum(0) - tp; fn = cm.sum(1) - tp
    d = 2 * tp + fp + fn
    return float(np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0).mean())


def latency(W, b, mu, sd, Xraw):
    """Standardisation + forward + argmax, one thread, after warm-up; median and p95 in ms."""
    def infer(x):
        return forward((x - mu) / sd, W, b).argmax(1)
    n = len(Xraw)
    for i in range(50):
        infer(Xraw[i % n:i % n + 1])
    t1 = []
    for i in range(1000):
        x = Xraw[i % n:i % n + 1]; t0 = time.perf_counter(); infer(x); t1.append(time.perf_counter() - t0)
    xb = Xraw[np.arange(1024) % n]; tb = []
    for _ in range(5):
        infer(xb)
    for _ in range(100):
        t0 = time.perf_counter(); infer(xb); tb.append(time.perf_counter() - t0)
    t1, tb = 1e3 * np.array(t1), 1e3 * np.array(tb)
    return dict(latency_ms_batch1_median=float(np.median(t1)), latency_ms_batch1_p95=float(np.percentile(t1, 95)),
                latency_ms_batch1024_median=float(np.median(tb)), latency_ms_batch1024_p95=float(np.percentile(tb, 95)),
                latency_note='numpy fp32, 1 thread, standardisation+forward+argmax, raw-CSV parsing/encoding excluded')


def evaluate(D, r, selected, cls_names, seed):
    te = np.where(D['part'] == 2)[0]
    W, b = r['weights']; classes = r['train_classes']
    yt = D['y'][te]; yp = predict(D['Xn'], te, W, b, classes)
    test_cls = np.unique(yt)
    seen = np.intersect1d(test_cls, classes)
    labels = np.union1d(test_cls, classes)
    pr, rc, f1, sup = precision_recall_fscore_support(yt, yp, labels=labels, zero_division=0)
    name = lambda c: str(cls_names[c])
    out = dict(kind='test_eval', dataset=DATASET, std_split=STD_SPLIT, arm=r['arm'], split=STD_SPLIT if r['arm'] == 'standard' else
               STD_SPLIT + '+group_dedup', task=r['task'], seed=seed, layers=r['layers'], width=r['width'], lr=r['lr'],
               selected_on='validation', is_selected=selected, val_macro_f1=r['val_macro_f1'], best_epoch=r['best_epoch'],
               macro_f1=f1_score(yt, yp, labels=test_cls, average='macro', zero_division=0),
               macro_f1_seen_classes=f1_score(yt, yp, labels=seen, average='macro', zero_division=0) if len(seen) else None,
               macro_f1_sklearn_default=f1_score(yt, yp, average='macro', zero_division=0),
               accuracy=accuracy_score(yt, yp), n_test=int(len(te)),
               classes_in_test_not_in_train={name(c): int((yt == c).sum()) for c in np.setdiff1d(test_cls, classes)},
               per_class={name(l): dict(precision=float(a), recall=float(q), f1=float(f), support=int(s))
                          for l, a, q, f, s in zip(labels, pr, rc, f1, sup)},
               confusion=confusion_matrix(yt, yp, labels=labels).tolist(), labels=[name(l) for l in labels],
               train_classes=[name(c) for c in classes], params=r['params'],
               weight_bytes_fp32=4 * r['params'], weight_bytes_note='weights+biases only, not total runtime memory',
               n_features=int(D['Xn'].shape[1]))
    if selected:
        rng = np.random.default_rng(99 + seed)
        bs = [macro_f1_fast(yt[k], yp[k], test_cls) for k in (rng.integers(0, len(te), len(te)) for _ in range(BOOT))]
        out.update(boot_ci_lo=float(np.percentile(bs, 2.5)), boot_ci_hi=float(np.percentile(bs, 97.5)))
        xs = D['Xn'][te[:2048]] * D['sd'] + D['mu']
        out.update(latency(W, b, D['mu'], D['sd'], xs.astype(np.float32)))
    return out


def select_and_test(results, fout, cls_names, seed):
    key = lambda r: (-r['val_macro_f1'], r['params'], r['lr'])
    for (arm, task) in sorted({(r['arm'], r['task']) for r in results}):
        rs = [r for r in results if r['arm'] == arm and r['task'] == task]
        arch_best = [sorted([r for r in rs if (r['layers'], r['width']) == a], key=key)[0] for a in ARCHS]
        chosen = sorted(arch_best, key=key)[0]
        D = DATA[(arm, task)]
        names = cls_names if task == 'multiclass' else np.array(['benign', 'attack'], dtype=object)
        for r in (arch_best if TEST_EVAL == 'per_arch' else [chosen]):
            e = evaluate(D, r, r is chosen, names, seed)
            fout.write(jdump(e) + '\n')
            if r is chosen:
                log(f'  seed {seed} {arm}/{task}: selected L{r["layers"]}N{r["width"]} lr{r["lr"]} '
                    f'val={r["val_macro_f1"]:.4f} test={e["macro_f1"]:.4f}')
        fout.flush()


# ---------------------------------------------------------------- main
def main():
    global DATA
    if os.path.exists(OUT):                                  # never append to an old run
        os.replace(OUT, OUT + time.strftime('.old_%Y%m%d_%H%M%S'))
    files = csv_files()
    log(f'CODE VERSION {CODE_VERSION} | dataset={DATASET} | split={SPLIT_MODE} | tasks={TASKS} | seeds={SEEDS} | '
        f'opt={OPTIMISER} lrs={LRS} transform={NUM_TRANSFORM} | out={OUT}')
    log(f'workers={NJOBS} (os.cpu_count={os.cpu_count()}), BLAS threads per process='
        f'{[i.get("num_threads") for i in threadpool_info()]}')
    fout = open(OUT, 'w')
    cfg = dict(kind='config', dataset=DATASET, root=ROOT, files=[os.path.basename(f) for f in files], seeds=SEEDS,
               archs=ARCHS, lrs=LRS, max_epochs=MAX_EPOCHS, min_epochs=MIN_EPOCHS, patience=PATIENCE, batch=BS,
               train_cap_benign=TRAIN_CAP_BENIGN, train_cap_attack=TRAIN_CAP_ATTACK, eval_max=EVAL_MAX,
               eval_min_per_class=EVAL_MIN_PER_CLASS, split=STD_SPLIT, tasks=TASKS, conflict_policy=CONFLICT_POLICY,
               test_eval=TEST_EVAL, max_cat=MAX_CAT, top_cat=TOP_CAT, optimiser=OPTIMISER, num_transform=NUM_TRANSFORM, loss='softmax cross-entropy',
               selection='per seed: lr per architecture and final (arch, lr) by validation macro-F1; '
                         'ties -> fewer parameters, then smaller lr')
    I = pass1(files)
    cfg['schema'] = I['schema']
    fout.write(jdump(cfg) + '\n')
    GR = build_groups(I)
    tpart = None
    if SPLIT_MODE == 'global_time':
        tpart, bounds = time_partition(I, GR)
        GR['audit']['time_split_boundaries'] = bounds
        log('global time split', bounds)
    elif SPLIT_MODE == 'class_time':
        tpart, bounds = class_time_partition(I, GR)
        GR['audit']['time_split_boundaries_per_class'] = bounds
        for c, bd in bounds.items():
            log(f'class-time split {c:>12}:', ' | '.join(f"{p} {d['rows']:,} {d['t_min']}..{d['t_max']}"
                                                          for p, d in bd.items()))
    fout.write(jdump(GR['audit']) + '\n'); fout.flush()
    log(f'groups {GR["G"]:,}  dup_row_frac {GR["audit"]["dup_row_frac"]:.3f}  '
        f'conflict(multi) rows {GR["audit"]["rows_conflict_multi"]:,}  no-time rows {GR["audit"]["rows_dropped_no_time"]:,}')

    SELS = {}
    for seed in range(SEEDS):
        SELS[seed], aud = build_selections(I, GR, seed, tpart)
        fout.write(jdump(aud) + '\n')
        if seed == 0:
            for k in ['standard_sampled'] + [f'group_dedup_{t}' for t in TASKS]:
                log(f'seed0 {k} train counts:', aud[k]['counts']['train'], '| test:', aud[k]['counts']['test'])
            log('seed0 classes missing from train:', aud.get('classes_missing_from_train'))
    fout.flush()
    need = np.unique(np.concatenate([s['gid'] for d in SELS.values() for s in d.values()]))
    log(f'rows to materialise: {len(need):,}')
    del GR
    RAW = pass2(files, I, need)
    cls_names = I['names']

    ctx = mp.get_context('fork')
    for seed in range(SEEDS):
        DATA, feat_logged = {}, {}
        for (arm, task), sel in SELS[seed].items():
            if (arm, 'binary') in DATA and SELS[seed][(arm, 'binary')] is sel:     # same rows -> reuse X
                X = DATA[(arm, 'binary')]
                DATA[(arm, task)] = dict(X, y=sel['ytype'] if task == 'multiclass' else sel['ybin'])
                continue
            X, fnames, info = featurise(RAW, sel)
            tr = sel['part'] == 0
            mu = X[tr].mean(0); sd = X[tr].std(0); sd[sd < 1e-6] = 1
            Xn = ((X - mu) / sd).astype(np.float32); del X
            DATA[(arm, task)] = dict(Xn=Xn, mu=mu.astype(np.float32), sd=sd.astype(np.float32), part=sel['part'],
                                     y=sel['ytype'] if task == 'multiclass' else sel['ybin'])
            feat_logged['/'.join((arm, task))] = dict(n_features=len(fnames), features=fnames, **info)
        fout.write(jdump(dict(kind='audit_features', dataset=DATASET, seed=seed, **feat_logged)) + '\n')
        jobs = [(arm, task, L, N, lr, seed) for (arm, task) in DATA for (L, N) in ARCHS for lr in LRS]
        log(f'seed {seed}: {len(jobs)} trainings')
        results = []
        with ctx.Pool(NJOBS, initializer=_init_worker) as pool:
            for i, r in enumerate(pool.imap_unordered(search_worker, jobs), 1):
                results.append(r)
                rec = {k: v for k, v in r.items() if k != 'weights'}
                rec.update(kind='val_search', dataset=DATASET, std_split=STD_SPLIT)
                rec['train_classes'] = [str((cls_names if r['task'] == 'multiclass' else ['benign', 'attack'])[c])
                                        for c in r['train_classes']]
                fout.write(jdump(rec) + '\n'); fout.flush()
                if i % 12 == 0 or i == 1:
                    log(f'  {i}/{len(jobs)} {r["arm"]}/{r["task"]} L{r["layers"]}N{r["width"]} lr{r["lr"]} '
                        f'val={r["val_macro_f1"]:.3f} ep={r["best_epoch"]}/{r["stopped_epoch"]} '
                        f'{r["train_seconds"] / max(r["stopped_epoch"], 1):.1f}s/epoch')
        select_and_test(results, fout, cls_names, seed)          # parent process, pool closed -> clean latency
        del results; DATA = {}
    fout.close()
    log('WROTE', OUT)
    analyse([OUT])


# ---------------------------------------------------------------- E6: statistics
def holm(p):
    p = np.asarray(p, float); m = len(p); adj = np.empty(m); run = 0.0
    for i, k in enumerate(np.argsort(p)):
        run = max(run, (m - i) * p[k]); adj[k] = min(1.0, run)
    return adj


def tci(x):
    from scipy import stats
    x = np.asarray(x, float); n = len(x)
    if n < 2:
        return float(x.mean()), None, None, None
    m, s = x.mean(), x.std(ddof=1); h = stats.t.ppf(0.975, n - 1) * s / math.sqrt(n)
    return float(m), float(s), float(m - h), float(m + h)


def paired(x, y):
    from scipy import stats
    x, y = np.asarray(x, float), np.asarray(y, float); d = x - y; nz = d[d != 0]
    m, s, lo, hi = tci(d)
    if len(nz) == 0:
        return dict(n=len(d), mean_diff=m, ci_lo=lo, ci_hi=hi, median_diff=float(np.median(d)), p=1.0, rank_biserial=0.0)
    r = stats.rankdata(np.abs(nz)); wp, wm = r[nz > 0].sum(), r[nz < 0].sum()
    return dict(n=len(d), mean_diff=m, ci_lo=lo, ci_hi=hi, median_diff=float(np.median(d)),
                p=float(stats.wilcoxon(x, y).pvalue), rank_biserial=float((wp - wm) / (wp + wm)))


def analyse(paths):
    from scipy import stats
    recs = [json.loads(l) for p in paths for l in open(p) if l.strip()]
    te = pd.DataFrame([r for r in recs if r['kind'] == 'test_eval'])
    va = pd.DataFrame([r for r in recs if r['kind'] == 'val_search'])
    if te.empty:
        log('no test_eval records'); return
    for d in (te, va):
        d['arch'] = 'L' + d['layers'].astype(str) + 'N' + d['width'].astype(str)
        if 'std_split' in d:                                   # keep different split protocols apart
            multi = d.groupby('dataset').std_split.transform('nunique') > 1
            d.loc[multi, 'dataset'] = d.loc[multi, 'dataset'] + '[' + d.loc[multi, 'std_split'] + ']'
    S = {}
    pd.set_option('display.width', 200)
    # 1. final (validation-selected) model, test performance
    sel = te[te.is_selected]
    rows = []
    for (ds, arm, task), g in sel.groupby(['dataset', 'arm', 'task']):
        m, s, lo, hi = tci(g.macro_f1)
        rows.append(dict(dataset=ds, arm=arm, task=task, seeds=len(g), test_macro_f1_mean=m, sd_over_seeds=s,
                         t95_lo=lo, t95_hi=hi, median_boot95_lo=g.boot_ci_lo.median(), median_boot95_hi=g.boot_ci_hi.median(),
                         seen_classes_macro_f1_mean=g.macro_f1_seen_classes.mean(),
                         modal_config=(g.arch + ' lr' + g.lr.astype(str)).mode().iloc[0],
                         latency_ms_b1_median=g.latency_ms_batch1_median.median()))
    S['selected_models'] = rows
    print('\n== Validation-selected models on test (mean over seeds; seeds = run-to-run variability) ==')
    print(pd.DataFrame(rows).to_string(index=False, float_format='%.4f'))
    # 2. standard vs group_dedup arm (paired by seed), Holm over all comparisons
    rows = []
    for (ds, task), g in sel.groupby(['dataset', 'task']):
        a = g[g.arm == 'standard'].set_index('seed').macro_f1; b = g[g.arm == 'group_dedup'].set_index('seed').macro_f1
        common = a.index.intersection(b.index)
        if len(common) >= 2:
            rows.append(dict(dataset=ds, task=task, comparison='standard - group_dedup', **paired(a[common], b[common])))
    if rows:
        for r, q in zip(rows, holm([r['p'] for r in rows])):
            r['p_holm'] = float(q)
        print('\n== Effect of group-aware de-duplication (Wilcoxon signed-rank, Holm) ==')
        print(pd.DataFrame(rows).to_string(index=False, float_format='%.4f'))
    S['dedup_effect'] = rows
    # 3. architecture effect on VALIDATION (per seed: best lr of each architecture)
    rows, pair_rows = [], []
    vb = va.groupby(['dataset', 'arm', 'task', 'seed', 'arch']).val_macro_f1.max().reset_index()
    for (ds, arm, task), g in vb.groupby(['dataset', 'arm', 'task']):
        M = g.pivot(index='seed', columns='arch', values='val_macro_f1').dropna()
        if M.shape[0] < 2 or M.shape[1] < 3:
            continue
        chi2, p = stats.friedmanchisquare(*[M[c].values for c in M.columns])
        rows.append(dict(dataset=ds, arm=arm, task=task, seeds=M.shape[0], friedman_chi2=float(chi2), p=float(p),
                         kendall_W=float(chi2 / (M.shape[0] * (M.shape[1] - 1))),
                         mean_rank={c: float(v) for c, v in M.rank(axis=1, ascending=False).mean().items()}))
        best = M.mean().idxmax(); pr = []
        for c in M.columns:
            if c != best:
                pr.append(dict(dataset=ds, arm=arm, task=task, comparison=f'{best} - {c}', **paired(M[best], M[c])))
        for r, q in zip(pr, holm([r['p'] for r in pr])):
            r['p_holm'] = float(q)
        pair_rows += pr
    S['architecture_effect_validation'] = rows; S['architecture_pairwise_validation'] = pair_rows
    if rows:
        print('\n== Architecture effect on validation (Friedman, seeds as blocks) ==')
        print(pd.DataFrame(rows).drop(columns='mean_rank').to_string(index=False, float_format='%.4f'))
    # 4. cross-dataset: ranking stability and transfer regret of the architecture recommendation
    dsets = sorted(va.dataset.unique())
    if len(dsets) >= 2:
        rk_rows, reg_rows = [], []
        for (arm, task), g in vb.groupby(['arm', 'task']):
            mv = g.groupby(['dataset', 'arch']).val_macro_f1.mean().unstack('dataset').dropna()
            if mv.shape[1] < 2:
                continue
            R = mv.rank(ascending=False)
            m, k = R.shape[1], R.shape[0]
            Ssum = ((R.sum(1) - R.sum(1).mean()) ** 2).sum()
            taus = {f'{a}~{b}': float(stats.kendalltau(R[a], R[b])[0]) for i, a in enumerate(R.columns) for b in R.columns[i + 1:]}
            rk_rows.append(dict(arm=arm, task=task, kendall_W_across_datasets=float(12 * Ssum / (m ** 2 * (k ** 3 - k))),
                                kendall_tau=taus, best_arch={d: mv[d].idxmax() for d in mv.columns}))
            tt = te[(te.arm == arm) & (te.task == task)]
            for src in mv.columns:
                for tgt in mv.columns:
                    if src == tgt:
                        continue
                    a_src, a_tgt = mv[src].idxmax(), mv[tgt].idxmax()
                    T = tt[tt.dataset == tgt].pivot_table(index='seed', columns='arch', values='macro_f1')
                    if a_src not in T or a_tgt not in T:
                        continue
                    r = dict(arm=arm, task=task, source=src, target=tgt, arch_from_source=a_src, arch_from_target=a_tgt,
                             target_test_f1_with_source_arch=float(T[a_src].mean()),
                             target_test_f1_with_target_arch=float(T[a_tgt].mean()))
                    r['regret'] = r['target_test_f1_with_target_arch'] - r['target_test_f1_with_source_arch']
                    if a_src != a_tgt:
                        r.update({f'paired_{k}': v for k, v in paired(T[a_tgt], T[a_src]).items()})
                    reg_rows.append(r)
        if reg_rows:
            ps = [r.get('paired_p', 1.0) for r in reg_rows]
            for r, q in zip(reg_rows, holm(ps)):
                r['p_holm'] = float(q)
        S['ranking_stability'] = rk_rows; S['transfer_regret'] = reg_rows
        print('\n== Ranking stability of architectures across datasets (validation) ==')
        print(pd.DataFrame(rk_rows).to_string(index=False))
        if reg_rows:
            print('\n== Transfer regret: architecture chosen on SOURCE validation, evaluated on TARGET test ==')
            print(pd.DataFrame(reg_rows)[['arm', 'task', 'source', 'target', 'arch_from_source', 'arch_from_target',
                                          'regret', 'p_holm']].to_string(index=False, float_format='%.4f'))
        print('NOTE: the three datasets have different feature schemas and label sets, so a model trained on one '
              'cannot be applied to another; "transfer" here means transfer of the ARCHITECTURE RECOMMENDATION.')
    out = paths[0].replace('.jsonl', '_summary.json') if len(paths) == 1 else 'cross_dataset_summary.json'
    with open(out, 'w') as f:
        f.write(jdump(S))
    log('WROTE', out)


if __name__ == '__main__':
    if ANALYSE:
        analyse([p.strip() for p in ANALYSE.split(',') if p.strip()])
    else:
        main()
