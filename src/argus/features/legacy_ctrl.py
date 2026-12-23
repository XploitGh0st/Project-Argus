"""
argus.features.legacy_ctrl (formerly argus_ml.nodefeat_ctrl) - Guard and control-derived
node features and score smoothing.

Extracts 13 NEW guard and control-derived numerical features per node on RTL dependency digraphs:
1. n_guard_conds: log1p distinct guard roots within 1-2 control_dep hops
2. guard_rarity_max: max comparator constant width / 32 among guards
3. guard_rarity_min: min comparator constant width / 32 among guards (or 0 if none)
4. guard_rarity_sum: sum of comparator constant width / 32 among guards
5. guard_set_size_min: log1p nodes guarded by smallest guard set
6. guard_set_size_inv: 1 / (smallest guard set size + 1)
7. guard_depth: backward control_dep chain depth, capped at 10
8. guard_cone_size: backward dataflow cone size of guard within 4 hops
9. guard_in_counter: 1 if guard root lies on counter cycle, else 0
10. guard_is_fsm: 1 if guard is FSM state or has fsm_trans edges, else 0
11. guarded_reaches_output: 1 if node reaches output port and guard rarity >= 0.5
12. pct_guard_rarity_max: design-relative percentile rank of guard_rarity_max
13. pct_guard_set_size_inv: design-relative percentile rank of guard_set_size_inv

Also provides graph score smoothing:
smooth_scores(p, edges, alpha, iters, edge_kinds)
"""

from __future__ import annotations

import collections
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.stats as stats
from scipy.sparse.csgraph import connected_components

CTRL_FEATURE_COLUMNS = [
    "n_guard_conds",
    "guard_rarity_max",
    "guard_rarity_min",
    "guard_rarity_sum",
    "guard_set_size_min",
    "guard_set_size_inv",
    "guard_depth",
    "guard_cone_size",
    "guard_in_counter",
    "guard_is_fsm",
    "guarded_reaches_output",
    "pct_guard_rarity_max",
    "pct_guard_set_size_inv",
]


def _parse_const_val(label: str) -> tuple[int, int, int]:
    """Parse Verilog constant string into (width, val_int, popcount)."""
    if not label:
        return 0, 0, 0
    s = str(label).strip().replace("_", "")
    m_sized = re.match(r"^(\d+)?'([bBhHdDoO])([0-9a-fA-FzxZX?]+)$", s)
    if m_sized:
        w_str, base, digits = m_sized.groups()
        base = base.lower()
        base_map = {"b": 2, "d": 10, "h": 16, "o": 8}
        radix = base_map.get(base, 10)
        clean_digits = re.sub(r"[zxZX?]", "0", digits)
        try:
            val = int(clean_digits, radix) if clean_digits else 0
        except ValueError:
            val = 0
        width = int(w_str) if w_str else max(1, val.bit_length())
        popcount = bin(val).count("1")
        return width, val, popcount

    if s.isdigit():
        val = int(s)
        return max(1, val.bit_length()), val, bin(val).count("1")

    return 0, 0, 0


def _is_cmp_op(label: str) -> bool:
    """Check if operator label represents a comparator."""
    if not label:
        return False
    return label in (
        "Eq",
        "Eql",
        "NotEq",
        "NotEql",
        "LessThan",
        "GreaterThan",
        "LessEq",
        "GreaterEq",
    )


def extract_ctrl_features(digraph_dict: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    """
    Extract 13 guard/control-derived features for each node in digraph_dict.

    Parameters
    ----------
    digraph_dict : dict
        Dict with 'nodes' and 'edges' lists.

    Returns
    -------
    X_ctrl : np.ndarray
        Array of shape (num_nodes, 13), dtype float32.
    columns : list[str]
        List of 13 feature names.
    """
    nodes = digraph_dict.get("nodes", [])
    edges = digraph_dict.get("edges", [])
    N = len(nodes)
    if N == 0:
        return np.zeros((0, len(CTRL_FEATURE_COLUMNS)), dtype=np.float32), CTRL_FEATURE_COLUMNS

    node_ids = [n["id"] for n in nodes]
    node_to_idx = {nid: i for i, nid in enumerate(node_ids)}

    type_arr = [n.get("type", "") for n in nodes]
    label_arr = [str(n.get("label", "")) for n in nodes]
    termtype_arr = [n.get("termtype", []) for n in nodes]

    ctrl_rows, ctrl_cols = [], []
    df_rows, df_cols = [], []
    fsm_nodes = np.zeros(N, dtype=np.float32)
    output_nodes = np.zeros(N, dtype=np.float32)

    for i, _n in enumerate(nodes):
        t = type_arr[i]
        lbl = label_arr[i].lower()
        tt = (
            [str(x).lower() for x in termtype_arr[i]]
            if isinstance(termtype_arr[i], list)
            else [str(termtype_arr[i]).lower()]
        )
        if t == "fsm_state" or "state" in lbl:
            fsm_nodes[i] = 1.0
        if "output" in tt:
            output_nodes[i] = 1.0

    for edge in edges:
        s_id = edge.get("src")
        d_id = edge.get("dst")
        if s_id not in node_to_idx or d_id not in node_to_idx:
            continue
        s = node_to_idx[s_id]
        d = node_to_idx[d_id]
        kind = edge.get("kind", "")
        if kind == "control_dep":
            ctrl_rows.append(s)
            ctrl_cols.append(d)
        elif kind == "dataflow":
            df_rows.append(s)
            df_cols.append(d)
        elif kind == "fsm_trans":
            fsm_nodes[s] = 1.0
            fsm_nodes[d] = 1.0

    # Build sparse adjacency matrices
    adj_ctrl = sp.csr_matrix(
        (np.ones(len(ctrl_rows), dtype=np.float32), (ctrl_rows, ctrl_cols)), shape=(N, N)
    )
    adj_bwd_ctrl = adj_ctrl.T.tocsr()

    # 1-2 backward control hops: guards of node i
    # A_guard[i, g] == 1 means g is a 1-hop or 2-hop guard of i
    A_guard = (adj_bwd_ctrl + adj_bwd_ctrl.dot(adj_bwd_ctrl) > 0).astype(np.float32).tocsr()

    # 1. n_guard_conds
    guard_counts = np.array(A_guard.sum(axis=1)).flatten()
    n_guard_conds = np.log1p(guard_counts).astype(np.float32)

    # Comparator rarity per node
    # Find comparator nodes and their constant widths
    is_const = np.zeros(N, dtype=np.float32)
    const_w = np.zeros(N, dtype=np.float32)
    for i in range(N):
        if type_arr[i] == "const":
            is_const[i] = 1.0
            w, _, _ = _parse_const_val(label_arr[i])
            const_w[i] = float(w)

    is_cmp = np.zeros(N, dtype=np.float32)
    cmp_width = np.zeros(N, dtype=np.float32)
    for i in range(N):
        if type_arr[i] == "operator" and _is_cmp_op(label_arr[i]):
            is_cmp[i] = 1.0

    if df_rows:
        for s, d in zip(df_rows, df_cols, strict=False):
            if is_cmp[d] == 1.0 and is_const[s] == 1.0:
                cmp_width[d] = max(cmp_width[d], const_w[s])

    # Guard node rarity: comparator width / 32.0 (capped at 1.0)
    # If a signal is directly fed by a comparator, inherit comparator rarity
    node_rarity = np.clip(cmp_width / 32.0, 0.0, 1.0).astype(np.float32)
    if df_rows:
        for s, d in zip(df_rows, df_cols, strict=False):
            if is_cmp[s] == 1.0 and node_rarity[s] > node_rarity[d]:
                node_rarity[d] = node_rarity[s]

    # 2, 3, 4. guard_rarity_max, guard_rarity_min, guard_rarity_sum
    guard_rarity_sum = np.array(A_guard.dot(node_rarity)).flatten().astype(np.float32)
    guard_rarity_max = np.zeros(N, dtype=np.float32)
    guard_rarity_min = np.zeros(N, dtype=np.float32)

    nnz_guard = A_guard.nnz
    if nnz_guard > 0:
        row_lens = np.diff(A_guard.indptr)
        row_indices = np.repeat(np.arange(N), row_lens)
        col_rarities = node_rarity[A_guard.indices]
        np.maximum.at(guard_rarity_max, row_indices, col_rarities)

        # For min, only consider nodes with positive guard counts
        pos_rarity = np.where(col_rarities > 0, col_rarities, 999.0)
        temp_min = np.full(N, 999.0, dtype=np.float32)
        np.minimum.at(temp_min, row_indices, pos_rarity)
        guard_rarity_min = np.where(temp_min < 990.0, temp_min, 0.0).astype(np.float32)

    # 5, 6. guard_set_size_min, guard_set_size_inv
    # How many nodes does each guard guard? Column sum of A_guard
    guard_sizes = np.array(A_guard.sum(axis=0)).flatten().astype(np.float32)
    inv_sizes = np.zeros_like(guard_sizes, dtype=np.float32)
    pos_guard_mask = guard_sizes > 0
    inv_sizes[pos_guard_mask] = 1.0 / (guard_sizes[pos_guard_mask] + 1.0)

    guard_set_size_inv = np.zeros(N, dtype=np.float32)
    if nnz_guard > 0:
        col_inv = inv_sizes[A_guard.indices]
        np.maximum.at(guard_set_size_inv, row_indices, col_inv)

    guard_set_size_min = np.zeros(N, dtype=np.float32)
    pos_inv_mask = guard_set_size_inv > 0
    guard_set_size_min[pos_inv_mask] = np.log1p(
        np.maximum(0.0, 1.0 / guard_set_size_inv[pos_inv_mask] - 1.0)
    ).astype(np.float32)

    # 7. guard_depth (backward control_dep chain depth, capped at 10)
    guard_depth = np.zeros(N, dtype=np.float32)
    v = np.ones(N, dtype=np.float32)
    A_bwd_bool = (adj_bwd_ctrl > 0).astype(np.float32)
    for _ in range(10):
        v = (A_bwd_bool.dot(v) > 0).astype(np.float32)
        guard_depth += v

    # 8. guard_cone_size (backward dataflow cone size of guard within 4 hops)
    adj_df = sp.csr_matrix(
        (np.ones(len(df_rows), dtype=np.float32), (df_rows, df_cols)), shape=(N, N)
    )
    adj_bwd_df = (adj_df.T > 0).astype(np.float32)
    v1 = adj_bwd_df
    v2 = (v1.dot(adj_bwd_df) > 0).astype(np.float32)
    v3 = (v2.dot(adj_bwd_df) > 0).astype(np.float32)
    v4 = (v3.dot(adj_bwd_df) > 0).astype(np.float32)
    cone_mat = (sp.eye(N, dtype=np.float32) + v1 + v2 + v3 + v4 > 0).astype(np.float32)
    node_cone_sizes = np.array(cone_mat.sum(axis=1)).flatten().astype(np.float32)

    guard_cone_size = np.zeros(N, dtype=np.float32)
    if nnz_guard > 0:
        col_cones = node_cone_sizes[A_guard.indices]
        max_cones = np.zeros(N, dtype=np.float32)
        np.maximum.at(max_cones, row_indices, col_cones)
        guard_cone_size = np.log1p(max_cones).astype(np.float32)

    # 9. guard_in_counter (1 if guard root lies on counter cycle)
    in_counter_cycle = np.zeros(N, dtype=np.float32)
    if df_rows:
        n_scc, scc_labels = connected_components(adj_df, directed=True, connection="strong")
        scc_counts = collections.Counter(scc_labels)
        for i in range(N):
            if scc_counts[scc_labels[i]] > 1:
                in_counter_cycle[i] = 1.0
    guard_in_counter = np.where(A_guard.dot(in_counter_cycle) > 0, 1.0, 0.0).astype(np.float32)

    # 10. guard_is_fsm (1 if guard is FSM state or has fsm_trans edges)
    guard_is_fsm = np.where(A_guard.dot(fsm_nodes) > 0, 1.0, 0.0).astype(np.float32)

    # 11. guarded_reaches_output (1 if node reaches output port and guard rarity >= 0.5)
    # Check output reachability via forward all-edges BFS or backward from outputs
    reaches_output = np.zeros(N, dtype=np.float32)
    if output_nodes.sum() > 0:
        # 10-hop backward reachability from primary outputs
        adj_all = sp.csr_matrix(
            (
                np.ones(len(df_rows) + len(ctrl_rows), dtype=np.float32),
                (df_rows + ctrl_rows, df_cols + ctrl_cols),
            ),
            shape=(N, N),
        )
        adj_bwd_all = (adj_all.T > 0).astype(np.float32)
        vo = output_nodes.copy()
        for _ in range(10):
            reaches_output = np.maximum(reaches_output, vo)
            vo = (adj_bwd_all.dot(vo) > 0).astype(np.float32)
        reaches_output = np.maximum(reaches_output, vo)

    guarded_reaches_output = np.where(
        (guard_rarity_max >= 0.5) & (reaches_output > 0), 1.0, 0.0
    ).astype(np.float32)

    # 12, 13. Design-relative percentiles
    pct_guard_rarity_max = (stats.rankdata(guard_rarity_max) / float(N)).astype(np.float32)
    pct_guard_set_size_inv = (stats.rankdata(guard_set_size_inv) / float(N)).astype(np.float32)

    # Stack columns
    X_ctrl = np.column_stack(
        [
            n_guard_conds,
            guard_rarity_max,
            guard_rarity_min,
            guard_rarity_sum,
            guard_set_size_min,
            guard_set_size_inv,
            guard_depth,
            guard_cone_size,
            guard_in_counter,
            guard_is_fsm,
            guarded_reaches_output,
            pct_guard_rarity_max,
            pct_guard_set_size_inv,
        ]
    ).astype(np.float32)

    # Zero any NaNs/Infs defensively
    np.nan_to_num(X_ctrl, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    return X_ctrl, CTRL_FEATURE_COLUMNS


def smooth_scores(
    p: np.ndarray,
    edges: list[dict[str, Any]],
    node_to_idx: dict[str, int],
    alpha: float = 0.3,
    iters: int = 2,
    edge_kinds: tuple[str, ...] = ("control_dep", "dataflow"),
) -> np.ndarray:
    """
    Graph score smoothing:
    p^(t) = (1 - alpha) * p^(t-1) + alpha * (D^-1 A p^(t-1))
    over undirected graph of selected edge_kinds.
    """
    if alpha <= 0.0 or iters <= 0 or len(p) == 0:
        return p.copy()

    N = len(p)
    rows, cols = [], []
    allowed_kinds = set(edge_kinds)

    for e in edges:
        if e.get("kind") in allowed_kinds:
            s_id = e.get("src")
            d_id = e.get("dst")
            if s_id in node_to_idx and d_id in node_to_idx:
                s = node_to_idx[s_id]
                d = node_to_idx[d_id]
                # Undirected
                rows.extend([s, d])
                cols.extend([d, s])

    if not rows:
        return p.copy()

    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(N, N))
    # Make strictly binary and eliminate self loops
    adj = (adj > 0).astype(np.float32)
    adj.setdiag(0.0)
    adj.eliminate_zeros()

    deg = np.array(adj.sum(axis=1)).flatten()
    inv_deg = np.zeros_like(deg, dtype=np.float32)
    pos_deg_mask = deg > 0
    inv_deg[pos_deg_mask] = 1.0 / deg[pos_deg_mask]
    D_inv = sp.diags(inv_deg)
    norm_adj = D_inv.dot(adj)

    p_curr = p.copy().astype(np.float32)
    deg_zero_mask = deg == 0

    for _ in range(iters):
        neigh_mean = norm_adj.dot(p_curr)
        # For disconnected nodes, neighbour mean is self
        neigh_mean = np.where(deg_zero_mask, p_curr, neigh_mean)
        p_curr = (1.0 - alpha) * p_curr + alpha * neigh_mean

    return p_curr


def tune_smoothing_alpha(
    train_bids_by_family: dict[str, list[str]],
    data: dict[str, dict[str, Any]],
    candidate_alphas: Sequence[float] = (0.0, 0.3, 0.6),
    is_ctrl: bool = True,
    seed: int = 42,
) -> float:
    """
    Inner Leave-One-Training-Family-Out validation to select best alpha in candidate_alphas.
    Uses PR-AUC (Average Precision) as the criterion.
    Never observes the outer held-out family.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score

    train_fams = list(train_bids_by_family.keys())
    if len(train_fams) < 2:
        return 0.0

    edge_kinds = ("control_dep", "dataflow") if is_ctrl else ("dataflow",)
    alpha_scores: dict[float, list[float]] = {a: [] for a in candidate_alphas}

    for inner_h_fam in train_fams:
        inner_train_bids = [
            bid for fam, bids in train_bids_by_family.items() if fam != inner_h_fam for bid in bids
        ]
        inner_test_bids = train_bids_by_family[inner_h_fam]

        # Prepare downsampled train matrix
        rng = np.random.RandomState(seed)
        X_tr_list, y_tr_list, fam_tr_list = [], [], []
        for bid in inner_train_bids:
            bd = data[bid]
            X = bd["X_ctrl"] if is_ctrl else bd["X_noctrl"]
            y = bd["y"]
            pos_idx = np.where(y == 1)[0]
            neg_idx = np.where(y == 0)[0]
            s_neg = rng.choice(
                neg_idx, size=min(len(neg_idx), 20 * max(1, len(pos_idx))), replace=False
            )
            sel = np.concatenate([pos_idx, s_neg])
            rng.shuffle(sel)
            X_tr_list.append(X[sel])
            y_tr_list.append(y[sel])
            fam_tr_list.extend([bd["family"]] * len(sel))

        X_train = np.vstack(X_tr_list)
        y_train = np.concatenate(y_tr_list)
        fam_counts = {f: fam_tr_list.count(f) for f in set(fam_tr_list)}
        weights = np.array([1.0 / fam_counts[f] for f in fam_tr_list], dtype=np.float32)
        weights = weights / np.sum(weights) * len(weights)  # type: ignore[assignment]

        clf = HistGradientBoostingClassifier(max_iter=100, l2_regularization=1.0, random_state=seed)
        clf.fit(X_train, y_train, sample_weight=weights)

        # Predict raw scores on inner test benchmarks
        raw_preds = {}
        for bid in inner_test_bids:
            bd = data[bid]
            X = bd["X_ctrl"] if is_ctrl else bd["X_noctrl"]
            raw_preds[bid] = clf.predict_proba(X)[:, 1]

        # Evaluate each alpha
        for a in candidate_alphas:
            bid_prs = []
            for bid in inner_test_bids:
                bd = data[bid]
                p_raw = raw_preds[bid]
                p_sm = smooth_scores(
                    p_raw, bd["edges"], bd["node_to_idx"], alpha=a, iters=2, edge_kinds=edge_kinds
                )
                if np.sum(bd["y"] == 1) > 0:
                    try:
                        pr = float(average_precision_score(bd["y"], p_sm))
                    except Exception:
                        pr = 0.0
                    bid_prs.append(pr)
            if bid_prs:
                alpha_scores[a].append(float(np.mean(bid_prs)))

    # Select alpha with highest macro PR-AUC across inner folds
    best_alpha = 0.0
    best_score = -1.0
    for a in candidate_alphas:
        mean_score = float(np.mean(alpha_scores[a])) if alpha_scores[a] else 0.0
        if mean_score > best_score:
            best_score = mean_score
            best_alpha = a

    return best_alpha
