#!/usr/bin/env python3
"""Reproducible Q1-Q4 analysis pipeline for spatial organization of CRC stroma."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '2'

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
RELEASE_INPUTS = ROOT / 'data/reference_inputs/stromal_organization'
PUBLIC_LAYOUT = RELEASE_INPUTS.is_dir()
if PUBLIC_LAYOUT:
    from regional_profiles import counts_for, geometry_for
else:
    from run_jbcb_review5_regional_profiles import counts_for, geometry_for

OUT_DIR = ROOT / 'results' / 'crc_stromal_organization'
OUT_TABLES = OUT_DIR / 'tables'
OUT_CACHE = OUT_DIR / 'plot_cache'
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_TABLES.mkdir(parents=True, exist_ok=True)
OUT_CACHE.mkdir(parents=True, exist_ok=True)

OFFSETS_1RING = ((0, -2), (0, 2), (-1, -1), (-1, 1), (1, -1), (1, 1))
RCTD_COLS = [
    'fibroblast_like', 'smooth_muscle_like', 'pericyte_like',
    'endothelial', 'immune', 'epithelial', 'enteric_glial'
]
EP_GENES_EXACT = {'EPCAM', 'CDH1', 'CLDN3', 'CLDN4', 'CLDN7', 'CEACAM5', 'CEACAM6', 'TSPAN8'}
DIST_BINS_UM = [(200.0, 500.0), (500.0, 800.0), (800.0, 1100.0), (1100.0, 1400.0), (1400.0, 1700.0), (1700.0, 2000.0)]


def shannon_entropy(labels) -> float:
    if len(labels) == 0:
        return np.nan
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log(p + 1e-12)))


def pairwise_l1_mean(M: np.ndarray) -> float:
    """Exact mean pairwise L1 distance across all rows of M (chunked, no subsampling)."""
    n = M.shape[0]
    if n < 3:
        return np.nan
    total = 0.0
    chunk = 200
    for i in range(0, n, chunk):
        blk = M[i:min(i + chunk, n)]
        diffs = np.abs(blk[:, None, :] - M[None, i:, :]).sum(axis=2)
        m_b = blk.shape[0]
        iu, ju = np.triu_indices(m_b, k=1)
        total += float(diffs[iu, ju].sum())
        if m_b < diffs.shape[1]:
            total += float(diffs[:, m_b:].sum())
    return total / (n * (n - 1) / 2.0)


def fast_overall_corr_dist(X: np.ndarray, mask: np.ndarray) -> tuple[float, float] | None:
    """Fast exact overall median pairwise Pearson corr and Euclidean dist (without pdist)."""
    idx = np.flatnonzero(mask)
    if len(idx) < 15:
        return None
    Xs = X[idx].astype(np.float64)
    Xc = Xs - Xs.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    keep = norms[:, 0] > 1e-8
    Xs = Xs[keep]
    Xc = Xc[keep] / norms[keep]
    n = len(Xs)
    if n < 15:
        return None
    C = Xc @ Xc.T
    sq = np.sum(Xs * Xs, axis=1, keepdims=True)
    D = np.sqrt(np.maximum(0.0, sq + sq.T - 2.0 * (Xs @ Xs.T)))
    iu, ju = np.triu_indices(n, k=1)
    return float(np.median(C[iu, ju])), float(np.median(D[iu, ju]))


def precompute_pairwise(X: np.ndarray, mask: np.ndarray, xy_um: np.ndarray):
    """Precompute upper-triangle Pearson corr, Euclidean distance, and physical distance."""
    idx = np.flatnonzero(mask)
    if len(idx) < 15:
        return None
    Xs = X[idx].astype(np.float64)
    Xc = Xs - Xs.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    keep = norms[:, 0] > 1e-8
    idx = idx[keep]
    Xs = Xs[keep]
    Xc = Xc[keep] / norms[keep]
    n = len(idx)
    if n < 15:
        return None
    C = Xc @ Xc.T
    sq = np.sum(Xs * Xs, axis=1, keepdims=True)
    D = np.sqrt(np.maximum(0.0, sq + sq.T - 2.0 * (Xs @ Xs.T)))
    P = xy_um[idx]
    psq = np.sum(P * P, axis=1, keepdims=True)
    PD = np.sqrt(np.maximum(0.0, psq + psq.T - 2.0 * (P @ P.T)))
    iu, ju = np.triu_indices(n, k=1)
    return dict(idx=idx, iu=iu, ju=ju, corr=C[iu, ju], dist=D[iu, ju], pdist=PD[iu, ju])


def summarize_pairwise(pre, dom_labels: np.ndarray) -> dict:
    if pre is None:
        return {}
    labs = dom_labels[pre['idx']]
    valid = pd.notna(labs)
    if valid.sum() < 15:
        return {}
    iu, ju = pre['iu'], pre['ju']
    pair_valid = valid[iu] & valid[ju]
    if pair_valid.sum() < 20:
        return {}
    same = pair_valid & (labs[iu] == labs[ju])
    diff = pair_valid & (labs[iu] != labs[ju])
    c = pre['corr']
    d = pre['dist']
    return dict(
        corr_overall=float(np.median(c[pair_valid])),
        corr_within=float(np.median(c[same])) if same.sum() >= 20 else np.nan,
        corr_cross=float(np.median(c[diff])) if diff.sum() >= 20 else np.nan,
        dist_overall=float(np.median(d[pair_valid])),
        dist_within=float(np.median(d[same])) if same.sum() >= 20 else np.nan,
        dist_cross=float(np.median(d[diff])) if diff.sum() >= 20 else np.nan,
        med_pdist=float(np.median(pre['pdist'][pair_valid])),
    )


def dist_matched_diff(pre_n, pre_f) -> tuple[float, float, int]:
    """Compare near vs far across shared physical distance bins (mean of bin median differences)."""
    if pre_n is None or pre_f is None:
        return np.nan, np.nan, 0
    cdiffs, ddiffs = [], []
    for lo, hi in DIST_BINS_UM:
        mn = (pre_n['pdist'] >= lo) & (pre_n['pdist'] < hi)
        mf = (pre_f['pdist'] >= lo) & (pre_f['pdist'] < hi)
        if mn.sum() >= 20 and mf.sum() >= 20:
            cdiffs.append(float(np.median(pre_n['corr'][mn]) - np.median(pre_f['corr'][mf])))
            ddiffs.append(float(np.median(pre_f['dist'][mf]) - np.median(pre_n['dist'][mn])))
    if not cdiffs:
        return np.nan, np.nan, 0
    return float(np.mean(cdiffs)), float(np.mean(ddiffs)), len(cdiffs)


def domain_segregation_metrics(near_mask: np.ndarray, far_mask: np.ndarray, dom_labels: np.ndarray):
    nf = near_mask | far_mask
    is_near = near_mask[nf].astype(int)
    d = dom_labels[nf]
    valid = pd.notna(d)
    is_near = is_near[valid]
    d = d[valid].astype(str)
    n_near = int((is_near == 1).sum())
    n_far = int((is_near == 0).sum())
    if n_near < 10 or n_far < 10:
        return None
    ct = pd.crosstab(d, is_near)
    for col in (0, 1):
        if col not in ct.columns:
            ct[col] = 0
    ct = ct[[0, 1]]
    p_far = ct[0] / n_far
    p_near = ct[1] / n_near
    tvd = float(0.5 * np.abs(p_near - p_far).sum())
    nmi = float(normalized_mutual_info_score(is_near, d))
    ari = float(adjusted_rand_score(is_near, d))
    chi2, _, _, _ = chi2_contingency(ct.to_numpy())
    k_eff = ct.shape[0]
    cramers_v = float(np.sqrt(chi2 / ((n_near + n_far) * max(1, min(2, k_eff) - 1))))

    dom_tot = ct[0] + ct[1]
    big = ct[dom_tot >= 10]
    if len(big) > 0:
        p_n_b = (big[1] + 0.5) / (n_near + 1.0)
        p_f_b = (big[0] + 0.5) / (n_far + 1.0)
        log2_or = np.log2(p_n_b / p_f_b)
        near_doms = set(big.index[log2_or > 1.0])
        far_doms = set(big.index[log2_or < -1.0])
        mixed_doms = set(big.index[(log2_or >= -1.0) & (log2_or <= 1.0)])
        frac_near_doms = float((log2_or > 1.0).mean())
        frac_far_doms = float((log2_or < -1.0).mean())
        frac_mixed_doms = float(((log2_or >= -1.0) & (log2_or <= 1.0)).mean())
        near_in_mixed = float(ct.loc[ct.index.isin(mixed_doms), 1].sum() / n_near)
        far_in_mixed = float(ct.loc[ct.index.isin(mixed_doms), 0].sum() / n_far)
        near_in_near = float(ct.loc[ct.index.isin(near_doms), 1].sum() / n_near)
        far_in_far = float(ct.loc[ct.index.isin(far_doms), 0].sum() / n_far)
    else:
        frac_near_doms = frac_far_doms = frac_mixed_doms = np.nan
        near_in_mixed = far_in_mixed = near_in_near = far_in_far = np.nan

    return dict(
        n_near=n_near, n_far=n_far, n_domains_active=int((dom_tot >= 10).sum()),
        tvd=tvd, nmi=nmi, ari=ari, cramers_v=cramers_v,
        frac_near_enriched_doms=frac_near_doms,
        frac_far_enriched_doms=frac_far_doms,
        frac_mixed_doms=frac_mixed_doms,
        near_in_near_dom=near_in_near,
        near_in_mixed_dom=near_in_mixed,
        far_in_far_dom=far_in_far,
        far_in_mixed_dom=far_in_mixed,
    )


def equal_umi_thin_section(C_broad, top2k_idx, total_umi, near, far, rng, q_pct: float = 25.0, min_floor: float = 1500.0):
    """Strict equal-UMI thinning: retain spots >= common UMI floor and thin EVERY kept spot to that exact floor."""
    floor = max(min_floor, float(min(np.percentile(total_umi[near], q_pct), np.percentile(total_umi[far], q_pct))))
    keep_n = near & (total_umi >= floor)
    keep_f = far & (total_umi >= floor)
    kf = keep_n | keep_f
    X_eq = np.full((len(total_umi), len(top2k_idx)), np.nan, dtype=np.float32)
    tot_eq = np.full(len(total_umi), np.nan, dtype=np.float64)
    if keep_n.sum() < 15 or keep_f.sum() < 15:
        return X_eq, keep_n, keep_f, floor, tot_eq
    p_k = floor / total_umi[kf]
    C_hvg_kf = C_broad[kf][:, top2k_idx].astype(np.int64)
    C_rest_kf = np.maximum(0, total_umi[kf].astype(np.int64) - C_hvg_kf.sum(axis=1))
    Ct_hvg = rng.binomial(C_hvg_kf, p_k[:, None])
    Ct_rest = rng.binomial(C_rest_kf, p_k)
    tot_t = np.maximum(1.0, Ct_hvg.sum(axis=1) + Ct_rest)
    X_eq[kf] = np.log1p(Ct_hvg / tot_t[:, None] * 1e4).astype(np.float32)
    tot_eq[kf] = tot_t
    return X_eq, keep_n, keep_f, floor, tot_eq


def residualize_on_rctd(X_mat: np.ndarray, mask_ok: np.ndarray, W_rctd: np.ndarray) -> np.ndarray:
    R = np.full_like(X_mat, np.nan)
    if mask_ok.sum() < 30:
        return R
    cov = np.column_stack([np.ones(mask_ok.sum()), W_rctd[mask_ok][:, :-1]])
    Y = X_mat[mask_ok].astype(np.float64)
    beta = np.linalg.solve(cov.T @ cov + 1e-3 * np.eye(cov.shape[1]), cov.T @ Y)
    R[mask_ok] = (Y - cov @ beta).astype(np.float32)
    return R


def main() -> None:
    t0 = time.time()
    if PUBLIC_LAYOUT:
        manifest_path = ROOT / 'config/source_pipeline/source_counts_manifest.json'
        profiles = ROOT / 'data/table_inputs/regional_profiles'
        lineage_dir = RELEASE_INPUTS
        cell2location_dir = ROOT / 'data/reference_inputs/cell2location'
        cell2location_keymap = RELEASE_INPUTS / 'VAL_CELL2LOCATION_KEYMAP.tsv'
        rctd_dir = RELEASE_INPUTS / 'rctd_weights'
    else:
        manifest_path = ROOT / 'docs/interface_validation/evidence_strengthening_v1/source_counts_manifest.json'
        profiles = ROOT / 'results/interface_validation/review5_regional_profiles_v1'
        lineage_dir = ROOT / 'data/external/interface_validation/crc_reference'
        cell2location_dir = ROOT / 'data/external/interface_validation/valdeolivas/deconvolution'
        cell2location_keymap = ROOT / 'docs/interface_validation/review5_20261025/source_qualification/VAL_CELL2LOCATION_KEYMAP.tsv'
        rctd_dir = ROOT / 'results/interface_validation/review5_rctd_v1/all'
    manifest = json.loads(manifest_path.read_text())
    panels = pd.read_csv(profiles / 'gene_panels.tsv', sep='\t')
    elig_df = pd.read_csv(profiles / 'regional_eligibility.tsv', sep='\t')

    # Single-cell lineage reference (GSE132465, 61,508 cells) for objective lineage classification of DE genes
    sc_ref = pd.read_csv(
        lineage_dir / 'GSE132465_STAGE2_known_groups_mean_UMI_per_cell.tsv.gz',
        sep='\t'
    ).set_index('gene_symbol')
    sc_row_sum = sc_ref.sum(axis=1)
    pos_ref = sc_row_sum > 0
    sc_shares = sc_ref.div(sc_row_sum.where(pos_ref), axis=0)
    sc_shares['top_lineage'] = pd.Series(
        np.where(pos_ref, sc_ref.idxmax(axis=1), None),
        index=sc_ref.index,
        dtype=object,
    )

    c2l_mean = pd.read_csv(cell2location_dir / 'W_cell_density.csv').set_index('spot_id')
    c2l_mean.columns = [re.sub(r'^mean_spot_factors', '', c) for c in c2l_mean.columns]
    c2l_keys = pd.read_csv(cell2location_keymap, sep='\t')

    rng = np.random.default_rng(20261203)

    s1_rows = []
    q1_rows = []
    q2_rows = []
    q3_sim_rows = []
    q3_de_records = []
    q3_adj_records = []
    q4_rows = []

    for section in manifest['sections']:
        res = section['resource']
        pid = section['patient_id']
        sid = section['sample_id']
        print(f'[{res}] {pid} / {sid}', flush=True)

        counts, spots, gene_ids, symbols, qc, _, _ = counts_for(section)
        variants, blocks, _ = geometry_for(section, spots)
        near, far = variants['exacthex:stroma']
        tumor = spots.coarse_label.eq('tumor').to_numpy()
        stroma = spots.coarse_label.eq('stroma').to_numpy()
        norm_ep = spots.coarse_label.eq('normal epithelium').to_numpy()
        n_near, n_far, n_tumor = int(near.sum()), int(far.sum()), int(tumor.sum())

        xy_um = np.column_stack((
            spots['array_col'].to_numpy(float) * 50.0,
            spots['array_row'].to_numpy(float) * np.sqrt(3) * 50.0,
        ))

        e_row = elig_df[elig_df.sample_id.eq(sid) & elig_df.geometry.eq('exacthex') & elig_df.compartment.eq('stroma')].iloc[0]
        is_elig = bool(e_row.evaluable)
        elig_reason = str(e_row.reason) if 'reason' in e_row and pd.notna(e_row.reason) else ('evaluable' if is_elig else 'insufficient_spots_or_blocks')

        if res == 'GSE294385':
            near_nm, far_nm = variants['exacthex_no_muscularis:stroma']
        else:
            near_nm, far_nm = near, far

        p_res = panels[panels.resource.eq(res)].copy()
        assert np.array_equal(gene_ids, p_res.gene_id.to_numpy(str))
        broad_mask = p_res.broad.to_numpy(bool)
        broad_syms = symbols[broad_mask]

        total_umi = qc['total'].astype(np.float64)
        C_broad = counts[:, broad_mask].toarray()
        X_broad = np.log1p(C_broad / total_umi[:, None] * 1e4).astype(np.float32)

        gene_vars = np.var(X_broad, axis=0)
        top2k_idx = np.argsort(gene_vars)[-2000:]
        X_hvg = X_broad[:, top2k_idx]

        ep_excl = np.array([
            s.upper() in EP_GENES_EXACT or s.upper().startswith(('KRT', 'MUC'))
            for s in broad_syms[top2k_idx]
        ])
        X_hvg_noep = X_hvg[:, ~ep_excl]

        pca = PCA(n_components=20, random_state=11)
        Z_pca = pca.fit_transform(X_hvg)

        rctd_path = rctd_dir / sid / 'INFERRED_NORMALIZED_MIXTURE_WEIGHTS.tsv.gz'
        rctd_df = pd.read_csv(rctd_path, sep='\t').set_index('barcode').reindex(spots.barcode)
        W_rctd = rctd_df[RCTD_COLS].to_numpy(np.float64)
        rctd_ok = np.isfinite(W_rctd).all(axis=1)

        s1_rec = dict(
            resource=res, patient_id=pid, sample_id=sid,
            n_registered_spots=len(spots),
            n_annotated_stroma=int(stroma.sum()),
            n_annotated_tumor=n_tumor,
            n_near_stroma=n_near,
            n_far_stroma=n_far,
            n_near_blocks=int(len(np.unique(blocks[near]))),
            n_far_blocks=int(len(np.unique(blocks[far]))),
            evaluable=is_elig,
            status_note=elig_reason,
            med_umi_near=float(np.median(total_umi[near])) if n_near else np.nan,
            med_umi_far=float(np.median(total_umi[far])) if n_far else np.nan,
            med_genes_near=float(np.median(qc['detected'][near])) if n_near else np.nan,
            med_genes_far=float(np.median(qc['detected'][far])) if n_far else np.nan,
        )

        if not is_elig:
            for ci, col in enumerate(RCTD_COLS):
                s1_rec[f'rctd_{col}_near'] = float(np.mean(W_rctd[near & rctd_ok, ci])) if (near & rctd_ok).any() else np.nan
                s1_rec[f'rctd_{col}_far'] = float(np.mean(W_rctd[far & rctd_ok, ci])) if (far & rctd_ok).any() else np.nan
            s1_rec.update(
                umi_floor=np.nan, n_eq_near=0, n_eq_far=0, med_eq_umi_near=np.nan, med_eq_umi_far=np.nan,
                q10_floor=np.nan, n_q10_near=0, n_q10_far=0,
            )
            s1_rows.append(s1_rec)
            continue

        # Strict equal-UMI thinning (primary Q25 floor; RNG stream unchanged)
        X_eq, keep_n, keep_f, umi_floor, tot_eq = equal_umi_thin_section(C_broad, top2k_idx, total_umi, near, far, rng)
        X_eq_noep = X_eq[:, ~ep_excl]

        # Sensitivity 1: Q10 floor (~90% far retention) + Sensitivity 2: 10-seed Q25 stability (independent RNGs)
        rng_q10 = np.random.default_rng(20261290)
        X_q10, kn_q10, kf_q10, q10_floor, _ = equal_umi_thin_section(
            C_broad, top2k_idx, total_umi, near, far, rng_q10, q_pct=10.0, min_floor=1000.0
        )
        R_q10 = residualize_on_rctd(X_q10, (kn_q10 | kf_q10) & rctd_ok, W_rctd)
        pre_q10_n = precompute_pairwise(X_q10, kn_q10, xy_um)
        pre_q10_f = precompute_pairwise(X_q10, kf_q10, xy_um)
        pre_q10_rn = precompute_pairwise(R_q10, kn_q10 & rctd_ok, xy_um)
        pre_q10_rf = precompute_pairwise(R_q10, kf_q10 & rctd_ok, xy_um)
        if pre_q10_n and pre_q10_f and pre_q10_rn and pre_q10_rf:
            diff_corr_q10 = float(np.median(pre_q10_n['corr']) - np.median(pre_q10_f['corr']))
            diff_dist_q10 = float(np.median(pre_q10_f['dist']) - np.median(pre_q10_n['dist']))
            diff_dist_q10_rctd = float(np.median(pre_q10_rf['dist']) - np.median(pre_q10_rn['dist']))
            dm_corr_q10, _, _ = dist_matched_diff(pre_q10_n, pre_q10_f)
            _, dm_dist_q10_rctd, _ = dist_matched_diff(pre_q10_rn, pre_q10_rf)
        else:
            diff_corr_q10 = diff_dist_q10 = diff_dist_q10_rctd = dm_corr_q10 = dm_dist_q10_rctd = np.nan

        c10_list, d10_list, dr10_list = [], [], []
        for s_seed in range(101, 111):
            X_s, kn_s, kf_s, _, _ = equal_umi_thin_section(
                C_broad, top2k_idx, total_umi, near, far, np.random.default_rng(s_seed)
            )
            R_s = residualize_on_rctd(X_s, (kn_s | kf_s) & rctd_ok, W_rctd)
            ps_n = fast_overall_corr_dist(X_s, kn_s)
            ps_f = fast_overall_corr_dist(X_s, kf_s)
            psr_n = fast_overall_corr_dist(R_s, kn_s & rctd_ok)
            psr_f = fast_overall_corr_dist(R_s, kf_s & rctd_ok)
            if ps_n and ps_f and psr_n and psr_f:
                c10_list.append(ps_n[0] - ps_f[0])
                d10_list.append(ps_f[1] - ps_n[1])
                dr10_list.append(psr_f[1] - psr_n[1])
        diff_corr_eq_10seed = float(np.mean(c10_list)) if c10_list else np.nan
        diff_dist_eq_10seed = float(np.mean(d10_list)) if d10_list else np.nan
        diff_dist_eq_rctd_10seed = float(np.mean(dr10_list)) if dr10_list else np.nan

        s1_rec.update(
            umi_floor=round(umi_floor, 1),
            n_eq_near=int(keep_n.sum()),
            n_eq_far=int(keep_f.sum()),
            med_eq_umi_near=float(np.nanmedian(tot_eq[keep_n])),
            med_eq_umi_far=float(np.nanmedian(tot_eq[keep_f])),
            q10_floor=round(q10_floor, 1),
            n_q10_near=int(kn_q10.sum()),
            n_q10_far=int(kf_q10.sum()),
        )
        for ci, col in enumerate(RCTD_COLS):
            s1_rec[f'rctd_{col}_near'] = float(np.mean(W_rctd[near & rctd_ok, ci])) if (near & rctd_ok).any() else np.nan
            s1_rec[f'rctd_{col}_far'] = float(np.mean(W_rctd[far & rctd_ok, ci])) if (far & rctd_ok).any() else np.nan
        s1_rows.append(s1_rec)

        # Save spatial plot cache for representative sections
        src = ROOT / section['source_root']
        imaps = pd.read_csv(src / 'input_maps.tsv.gz', sep='\t')
        imaps = imaps[imaps['status'].eq('success')]
        if sid in {'SN124_A938797_Rep2', 'SN048_A416371_Rep1', 'M-ST-15', 'M-ST-29'}:
            cache_df = spots[['barcode', 'array_row', 'array_col', 'coarse_label', 'raw_label']].copy()
            cache_df['band'] = np.where(near, 'near', np.where(far, 'far', np.where(tumor, 'tumor', 'other')))
            for meth_c in ('M0_expr_kmeans', 'M3_spatial_leiden', 'M5_stagate_official'):
                sub = imaps[imaps['method_id'].eq(meth_c) & imaps['K'].eq(6) & imaps['replicate_id'].eq('seed_11')]
                if not sub.empty:
                    cache_df[f'{meth_c}_K6'] = sub.set_index('barcode').domain_label.reindex(spots.barcode).to_numpy()
            cache_df.to_csv(OUT_CACHE / f'{sid}_spatial_cache.tsv.gz', sep='\t', index=False)

        # Single-pipeline PCA k-means resolution sweep across K = 4, 6, 12, 20, 30
        sweep_k_maps = {}
        for K_sw in (4, 6, 12, 20, 30):
            km = KMeans(n_clusters=K_sw, n_init=5, random_state=11)
            sweep_k_maps[K_sw] = km.fit_predict(Z_pca).astype(str)

        # Residualize STRICT equal-UMI X_eq on RCTD 7-group shares
        kf = keep_n | keep_f
        kf_ok = kf & rctd_ok
        R_eq_rctd = np.full_like(X_hvg, np.nan)
        cov = np.column_stack([np.ones(kf_ok.sum()), W_rctd[kf_ok][:, :-1]])
        Y_eq = X_eq[kf_ok].astype(np.float64)
        beta_eq = np.linalg.solve(cov.T @ cov + 1e-3 * np.eye(cov.shape[1]), cov.T @ Y_eq)
        R_eq_rctd[kf_ok] = (Y_eq - cov @ beta_eq).astype(np.float32)

        # Precompute pairwise matrices ONCE per section
        pre_raw_n = precompute_pairwise(X_hvg, near, xy_um)
        pre_raw_f = precompute_pairwise(X_hvg, far, xy_um)
        pre_noep_n = precompute_pairwise(X_hvg_noep, near, xy_um)
        pre_noep_f = precompute_pairwise(X_hvg_noep, far, xy_um)
        pre_eq_n = precompute_pairwise(X_eq, keep_n, xy_um)
        pre_eq_f = precompute_pairwise(X_eq, keep_f, xy_um)
        pre_res_n = precompute_pairwise(R_eq_rctd, keep_n & rctd_ok, xy_um)
        pre_res_f = precompute_pairwise(R_eq_rctd, keep_f & rctd_ok, xy_um)

        dm_corr_eq, dm_dist_eq, dm_nbins_eq = dist_matched_diff(pre_eq_n, pre_eq_f)
        _, dm_dist_res, dm_nbins_res = dist_matched_diff(pre_res_n, pre_res_f)

        # GSE294385 no-muscularis sensitivity under STRICT equal-UMI thinning
        if res == 'GSE294385' and near_nm.sum() >= 20 and far_nm.sum() >= 20:
            X_eq_nm, kn_nm, kf_nm, _, _ = equal_umi_thin_section(C_broad, top2k_idx, total_umi, near_nm, far_nm, rng)
            kf_nm_ok = (kn_nm | kf_nm) & rctd_ok
            R_nm = np.full_like(X_hvg, np.nan)
            if kf_nm_ok.sum() >= 30:
                cov_nm = np.column_stack([np.ones(kf_nm_ok.sum()), W_rctd[kf_nm_ok][:, :-1]])
                Y_nm = X_eq_nm[kf_nm_ok].astype(np.float64)
                beta_nm = np.linalg.solve(cov_nm.T @ cov_nm + 1e-3 * np.eye(cov_nm.shape[1]), cov_nm.T @ Y_nm)
                R_nm[kf_nm_ok] = (Y_nm - cov_nm @ beta_nm).astype(np.float32)
            pre_nm_eq_n = precompute_pairwise(X_eq_nm, kn_nm, xy_um)
            pre_nm_eq_f = precompute_pairwise(X_eq_nm, kf_nm, xy_um)
            pre_nm_res_n = precompute_pairwise(R_nm, kn_nm & rctd_ok, xy_um)
            pre_nm_res_f = precompute_pairwise(R_nm, kf_nm & rctd_ok, xy_um)
        else:
            pre_nm_eq_n = pre_nm_eq_f = pre_nm_res_n = pre_nm_res_f = None

        # Q1 uniform PCA k-means resolution sweep (K = 4, 6, 12, 20, 30)
        for K_sw, dom_arr in sweep_k_maps.items():
            m_q1 = domain_segregation_metrics(near, far, dom_arr)
            if m_q1 is not None:
                q1_rows.append(dict(
                    resource=res, patient_id=pid, sample_id=sid,
                    method_id='pca_kmeans_sweep', K=K_sw, replicate_id='seed_11', **m_q1
                ))

        # Q1 + Q2 baseline maps
        for (meth, K_val, rep_id), g in imaps.groupby(['method_id', 'K', 'replicate_id']):
            dom_arr = g.set_index('barcode').domain_label.reindex(spots.barcode).to_numpy()
            m_q1 = domain_segregation_metrics(near, far, dom_arr)
            if m_q1 is not None:
                q1_rows.append(dict(
                    resource=res, patient_id=pid, sample_id=sid,
                    method_id=meth, K=int(K_val), replicate_id=rep_id, **m_q1
                ))

            rn = summarize_pairwise(pre_raw_n, dom_arr)
            rf = summarize_pairwise(pre_raw_f, dom_arr)
            nn_ep = summarize_pairwise(pre_noep_n, dom_arr)
            nf_ep = summarize_pairwise(pre_noep_f, dom_arr)
            en = summarize_pairwise(pre_eq_n, dom_arr)
            ef = summarize_pairwise(pre_eq_f, dom_arr)
            zn = summarize_pairwise(pre_res_n, dom_arr)
            zf = summarize_pairwise(pre_res_f, dom_arr)
            if not (rn and rf and en and ef and zn and zf):
                continue

            rec_q2 = dict(
                resource=res, patient_id=pid, sample_id=sid,
                method_id=meth, K=int(K_val), replicate_id=rep_id,
                med_pdist_near=rn['med_pdist'], med_pdist_far=rf['med_pdist'],
                near_corr_raw=rn['corr_overall'], far_corr_raw=rf['corr_overall'],
                diff_corr_overall_raw=rn['corr_overall'] - rf['corr_overall'],
                diff_corr_within_raw=rn['corr_within'] - rf['corr_within'],
                diff_corr_cross_raw=rn['corr_cross'] - rf['corr_cross'],
                diff_corr_overall_noep=nn_ep['corr_overall'] - nf_ep['corr_overall'],
                diff_corr_cross_noep=nn_ep['corr_cross'] - nf_ep['corr_cross'],
                near_corr_eq=en['corr_overall'], far_corr_eq=ef['corr_overall'],
                diff_corr_overall_eq=en['corr_overall'] - ef['corr_overall'],
                diff_corr_within_eq=en['corr_within'] - ef['corr_within'],
                diff_corr_cross_eq=en['corr_cross'] - ef['corr_cross'],
                diff_corr_distmatched_eq=dm_corr_eq,
                diff_dist_overall_raw=rf['dist_overall'] - rn['dist_overall'],
                diff_dist_cross_raw=rf['dist_cross'] - rn['dist_cross'],
                diff_dist_overall_eq=ef['dist_overall'] - en['dist_overall'],
                diff_dist_within_eq=ef['dist_within'] - en['dist_within'],
                diff_dist_cross_eq=ef['dist_cross'] - en['dist_cross'],
                diff_dist_distmatched_eq=dm_dist_eq,
                diff_dist_overall_eq_rctd=zf['dist_overall'] - zn['dist_overall'],
                diff_dist_within_eq_rctd=zf['dist_within'] - zn['dist_within'],
                diff_dist_cross_eq_rctd=zf['dist_cross'] - zn['dist_cross'],
                diff_dist_distmatched_eq_rctd=dm_dist_res,
                n_dist_bins_eq=dm_nbins_eq,
                diff_corr_overall_eq_10seed=diff_corr_eq_10seed,
                diff_dist_overall_eq_10seed=diff_dist_eq_10seed,
                diff_dist_overall_eq_rctd_10seed=diff_dist_eq_rctd_10seed,
                diff_corr_overall_q10=diff_corr_q10,
                diff_corr_distmatched_q10=dm_corr_q10,
                diff_dist_overall_q10=diff_dist_q10,
                diff_dist_overall_q10_rctd=diff_dist_q10_rctd,
                diff_dist_distmatched_q10_rctd=dm_dist_q10_rctd,
            )
            if pre_nm_eq_n is not None and pre_nm_res_n is not None:
                nmen = summarize_pairwise(pre_nm_eq_n, dom_arr)
                nmef = summarize_pairwise(pre_nm_eq_f, dom_arr)
                nmzn = summarize_pairwise(pre_nm_res_n, dom_arr)
                nmzf = summarize_pairwise(pre_nm_res_f, dom_arr)
                rec_q2['diff_dist_overall_nomusc_eq'] = nmef.get('dist_overall', np.nan) - nmen.get('dist_overall', np.nan)
                rec_q2['diff_dist_cross_nomusc_eq_rctd'] = nmzf.get('dist_cross', np.nan) - nmzn.get('dist_cross', np.nan)
            else:
                rec_q2['diff_dist_overall_nomusc_eq'] = np.nan
                rec_q2['diff_dist_cross_nomusc_eq_rctd'] = np.nan
            q2_rows.append(rec_q2)

        # Q3: Tumor proximity (both RAW and STRICT EQUAL-UMI!) & DE
        if n_tumor >= 20:
            tum_pb_c = C_broad[tumor].sum(axis=0).astype(np.float64)
            tum_pb_x = np.log1p(tum_pb_c / tum_pb_c.sum() * 1e6)[top2k_idx]
            tum_pb_noep = tum_pb_x[~ep_excl]

            def corr_to_vec(X_sub, vec):
                vc = vec - vec.mean()
                vc = vc / (np.linalg.norm(vc) + 1e-12)
                Xc = X_sub - np.nanmean(X_sub, axis=1, keepdims=True)
                Xc = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-12)
                return Xc @ vc

            sim_tum_raw = corr_to_vec(X_hvg, tum_pb_x)
            sim_tum_noep = corr_to_vec(X_hvg_noep, tum_pb_noep)
            sim_tum_eq = corr_to_vec(np.nan_to_num(X_eq, nan=0.0), tum_pb_x)
            sim_tum_eq_noep = corr_to_vec(np.nan_to_num(X_eq_noep, nan=0.0), tum_pb_noep)
            ep_idx = RCTD_COLS.index('epithelial')
            low_ep = rctd_ok & (W_rctd[:, ep_idx] < 0.15)

            if norm_ep.sum() >= 20:
                nep_pb_c = C_broad[norm_ep].sum(axis=0).astype(np.float64)
                nep_pb_x = np.log1p(nep_pb_c / nep_pb_c.sum() * 1e6)[top2k_idx]
                sim_nep_raw = corr_to_vec(X_hvg, nep_pb_x)
                sim_nep_eq = corr_to_vec(np.nan_to_num(X_eq, nan=0.0), nep_pb_x)
                diff_sim_nep_raw = float(np.median(sim_nep_raw[near]) - np.median(sim_nep_raw[far]))
                diff_sim_nep_eq = float(np.median(sim_nep_eq[keep_n]) - np.median(sim_nep_eq[keep_f]))
                non_neo_lbl = ';'.join(sorted(spots.loc[norm_ep, 'raw_label'].dropna().astype(str).unique()))
            else:
                diff_sim_nep_raw = diff_sim_nep_eq = np.nan
                non_neo_lbl = 'NA'

            # Direct equal-UMI correlation to 7 GSE132465 single-cell lineage pseudobulks
            hvg_syms = broad_syms[top2k_idx]
            in_sc = np.array([s in sc_ref.index for s in hvg_syms])
            sc_sub = sc_ref.loc[hvg_syms[in_sc], RCTD_COLS].to_numpy(np.float64)
            sc_sub_log = np.log1p(sc_sub / (sc_sub.sum(axis=0, keepdims=True) + 1e-12) * 1e4)
            X_eq_sc = np.nan_to_num(X_eq[:, in_sc], nan=0.0)
            sc_lineage_diffs = {}
            for li, lin_col in enumerate(RCTD_COLS):
                sim_lin = corr_to_vec(X_eq_sc, sc_sub_log[:, li])
                sc_lineage_diffs[f'diff_sim_sc_{lin_col}_eq'] = float(
                    np.median(sim_lin[keep_n]) - np.median(sim_lin[keep_f])
                )

            q3_sim_rows.append(dict(
                resource=res, patient_id=pid, sample_id=sid,
                n_near=n_near, n_far=n_far, n_tumor=n_tumor, n_non_neo_ref=int(norm_ep.sum()),
                non_neo_ref_raw_label=non_neo_lbl,
                med_sim_tumor_near=float(np.median(sim_tum_raw[near])),
                med_sim_tumor_far=float(np.median(sim_tum_raw[far])),
                diff_sim_tumor_raw=float(np.median(sim_tum_raw[near]) - np.median(sim_tum_raw[far])),
                diff_sim_tumor_eq=float(np.median(sim_tum_eq[keep_n]) - np.median(sim_tum_eq[keep_f])),
                diff_sim_tumor_eq_noep=float(np.median(sim_tum_eq_noep[keep_n]) - np.median(sim_tum_eq_noep[keep_f])),
                n_lowep_eq_near=int((keep_n & low_ep).sum()),
                n_lowep_eq_far=int((keep_f & low_ep).sum()),
                diff_sim_tumor_lowep_raw=(
                    float(np.median(sim_tum_raw[near & low_ep]) - np.median(sim_tum_raw[far & low_ep]))
                    if (near & low_ep).sum() >= 10 and (far & low_ep).sum() >= 10 else np.nan
                ),
                diff_sim_tumor_lowep_eq=(
                    float(np.median(sim_tum_eq[keep_n & low_ep]) - np.median(sim_tum_eq[keep_f & low_ep]))
                    if (keep_n & low_ep).sum() >= 10 and (keep_f & low_ep).sum() >= 10 else np.nan
                ),
                diff_sim_non_neo_ref_raw=diff_sim_nep_raw,
                diff_sim_non_neo_ref_eq=diff_sim_nep_eq,
                **sc_lineage_diffs,
            ))

            # Raw pseudobulk DE + no_muscularis
            c_n = C_broad[near].sum(axis=0).astype(np.float64)
            c_f = C_broad[far].sum(axis=0).astype(np.float64)
            log2fc = np.log2(c_n / float(total_umi[near].sum()) * 1e6 + 1.0) - np.log2(c_f / float(total_umi[far].sum()) * 1e6 + 1.0)
            if res == 'GSE294385' and near_nm.sum() >= 20 and far_nm.sum() >= 20:
                c_n2 = C_broad[near_nm].sum(axis=0).astype(np.float64)
                c_f2 = C_broad[far_nm].sum(axis=0).astype(np.float64)
                log2fc_nm = np.log2(c_n2 / float(total_umi[near_nm].sum()) * 1e6 + 1.0) - np.log2(c_f2 / float(total_umi[far_nm].sum()) * 1e6 + 1.0)
            else:
                log2fc_nm = log2fc

            # Spot-level RCTD + logUMI adjusted near-vs-far difference
            nf_ok = (near | far) & rctd_ok
            Y_b = X_broad[nf_ok].astype(np.float64)
            near_ind = near[nf_ok].astype(np.float64)
            X_des = np.column_stack([np.ones(nf_ok.sum()), near_ind, W_rctd[nf_ok][:, :-1], np.log10(total_umi[nf_ok])])
            b_de = np.linalg.solve(X_des.T @ X_des + 1e-4 * np.eye(X_des.shape[1]), X_des.T @ Y_b)
            adj_coef = b_de[1]

            for gi in range(len(broad_syms)):
                q3_de_records.append((res, pid, sid, broad_syms[gi], float(log2fc[gi]), float(log2fc_nm[gi])))
                q3_adj_records.append((res, pid, sid, broad_syms[gi], float(adj_coef[gi])))

        # Q4: Local neighborhood diversity & composition dispersion (evaluated on strict equal-UMI spots!)
        lattice = spots[['array_row', 'array_col']].to_numpy(int)
        coord_to_idx = {(int(r), int(c)): i for i, (r, c) in enumerate(lattice)}
        raw_labs = spots['raw_label'].fillna('NA').astype(str).to_numpy()
        coarse_labs = spots['coarse_label'].fillna('NA').astype(str).to_numpy()

        ring2_nontum_raw_ent = np.full(len(spots), np.nan)
        ring2_rctd_disp = np.full(len(spots), np.nan)
        for i in np.flatnonzero(near | far):
            r0, c0 = lattice[i]
            nb1 = [coord_to_idx[(r0 + dr, c0 + dc)] for dr, dc in OFFSETS_1RING if (r0 + dr, c0 + dc) in coord_to_idx]
            nb2_set = set(nb1)
            for j in nb1:
                rj, cj = lattice[j]
                for dr, dc in OFFSETS_1RING:
                    k = coord_to_idx.get((rj + dr, cj + dc))
                    if k is not None and k != i:
                        nb2_set.add(k)
            nb2 = list(nb2_set)
            if len(nb2) >= 6:
                nb2_nt = [j for j in nb2 if coarse_labs[j] != 'tumor']
                if len(nb2_nt) >= 3:
                    ring2_nontum_raw_ent[i] = shannon_entropy(raw_labs[nb2_nt])
                nb2_ok = [j for j in nb2 if rctd_ok[j]]
                if len(nb2_ok) >= 5:
                    ring2_rctd_disp[i] = pairwise_l1_mean(W_rctd[nb2_ok])

        def dist_to_cent(M, mask):
            Ms = M[mask]
            return np.linalg.norm(Ms - np.nanmean(Ms, axis=0, keepdims=True), axis=1)

        d_eq_n = dist_to_cent(X_eq, keep_n & rctd_ok)
        d_eq_f = dist_to_cent(X_eq, keep_f & rctd_ok)
        d_res_n = dist_to_cent(R_eq_rctd, keep_n & rctd_ok)
        d_res_f = dist_to_cent(R_eq_rctd, keep_f & rctd_ok)

        far_eq_idx = np.flatnonzero(keep_f & rctd_ok)
        ok_nb = np.isfinite(ring2_nontum_raw_ent[far_eq_idx]) & np.isfinite(d_eq_f)
        rho_far_nt = float(spearmanr(ring2_nontum_raw_ent[far_eq_idx][ok_nb], d_eq_f[ok_nb]).statistic) if ok_nb.sum() >= 15 else np.nan
        ok_rc = np.isfinite(ring2_rctd_disp[far_eq_idx]) & np.isfinite(d_eq_f)
        rho_far_rc = float(spearmanr(ring2_rctd_disp[far_eq_idx][ok_rc], d_eq_f[ok_rc]).statistic) if ok_rc.sum() >= 15 else np.nan

        c2l_disp_near = c2l_disp_far = np.nan
        if res == 'Valdeolivas':
            loc = c2l_keys[c2l_keys.sample_id.eq(sid)].set_index('barcode').reindex(spots.barcode)
            W36 = c2l_mean.reindex(loc.spot_id.to_numpy()).to_numpy(np.float64)
            ok36 = np.isfinite(W36).all(axis=1) & (W36.sum(axis=1) > 0)
            W36_s = np.zeros_like(W36)
            W36_s[ok36] = W36[ok36] / W36[ok36].sum(axis=1, keepdims=True)
            c2l_disp_near = pairwise_l1_mean(W36_s[near & ok36])
            c2l_disp_far = pairwise_l1_mean(W36_s[far & ok36])

        q4_rows.append(dict(
            resource=res, patient_id=pid, sample_id=sid,
            n_near=n_near, n_far=n_far,
            ring2_nontum_raw_ent_near=float(np.nanmedian(ring2_nontum_raw_ent[near])),
            ring2_nontum_raw_ent_far=float(np.nanmedian(ring2_nontum_raw_ent[far])),
            ring2_rctd_disp_near=float(np.nanmedian(ring2_rctd_disp[near])),
            ring2_rctd_disp_far=float(np.nanmedian(ring2_rctd_disp[far])),
            band_rctd_disp_near=pairwise_l1_mean(W_rctd[near & rctd_ok]),
            band_rctd_disp_far=pairwise_l1_mean(W_rctd[far & rctd_ok]),
            c2l_36_disp_near=c2l_disp_near,
            c2l_36_disp_far=c2l_disp_far,
            eq_dist_cent_near=float(np.median(d_eq_n)),
            eq_dist_cent_far=float(np.median(d_eq_f)),
            eq_rctd_dist_cent_near=float(np.median(d_res_n)),
            eq_rctd_dist_cent_far=float(np.median(d_res_f)),
            rho_far_ring2_nontum_vs_eqdist=rho_far_nt,
            rho_far_ring2_rctd_vs_eqdist=rho_far_rc,
        ))

    # Build summary tables & write TSVs
    s1_df = pd.DataFrame(s1_rows)
    q1_df = pd.DataFrame(q1_rows)
    q2_df = pd.DataFrame(q2_rows)
    q3_sim_df = pd.DataFrame(q3_sim_rows)
    q4_df = pd.DataFrame(q4_rows)

    # Hierarchical aggregation: replicates within (section, method, K) -> methods/K within section -> sections within patient
    q1_sec_mk = q1_df.groupby(['resource', 'patient_id', 'sample_id', 'method_id', 'K'], as_index=False).median(numeric_only=True)
    q1_pat_mk = q1_sec_mk.groupby(['resource', 'patient_id', 'method_id', 'K'], as_index=False).median(numeric_only=True)
    q1_res_mk = q1_pat_mk.groupby(['resource', 'method_id', 'K'], as_index=False).median(numeric_only=True)

    q2_sec_mk = q2_df.groupby(['resource', 'patient_id', 'sample_id', 'method_id', 'K'], as_index=False).median(numeric_only=True)
    q2_sec = q2_sec_mk.groupby(['resource', 'patient_id', 'sample_id'], as_index=False).median(numeric_only=True)
    q2_pat = q2_sec.groupby(['resource', 'patient_id'], as_index=False).median(numeric_only=True)
    q2_pat_mk = q2_sec_mk.groupby(['resource', 'patient_id', 'method_id', 'K'], as_index=False).median(numeric_only=True)
    q2_res_mk = q2_pat_mk.groupby(['resource', 'method_id', 'K'], as_index=False).median(numeric_only=True)

    q3_sim_pat = q3_sim_df.groupby(['resource', 'patient_id'], as_index=False).median(numeric_only=True)

    de_df = pd.DataFrame(q3_de_records, columns=['resource', 'patient_id', 'sample_id', 'gene_symbol', 'log2fc', 'log2fc_nomusc'])
    adj_df = pd.DataFrame(q3_adj_records, columns=['resource', 'patient_id', 'sample_id', 'gene_symbol', 'rctd_adj_diff'])
    de_pat = de_df.groupby(['resource', 'patient_id', 'gene_symbol'], as_index=False)[['log2fc', 'log2fc_nomusc']].mean()
    adj_pat = adj_df.groupby(['resource', 'patient_id', 'gene_symbol'], as_index=False)[['rctd_adj_diff']].mean()
    de_m = de_pat.merge(adj_pat, on=['resource', 'patient_id', 'gene_symbol'])
    de_sum = de_m.groupby(['resource', 'gene_symbol'], as_index=False).agg(
        n_patients=('patient_id', 'nunique'),
        mean_log2fc=('log2fc', 'mean'),
        median_log2fc=('log2fc', 'median'),
        n_pos_raw=('log2fc', lambda x: int((x > 0).sum())),
        n_neg_raw=('log2fc', lambda x: int((x < 0).sum())),
        mean_log2fc_nomusc=('log2fc_nomusc', 'mean'),
        n_pos_nomusc=('log2fc_nomusc', lambda x: int((x > 0).sum())),
        n_neg_nomusc=('log2fc_nomusc', lambda x: int((x < 0).sum())),
        mean_rctd_adj_diff=('rctd_adj_diff', 'mean'),
        n_pos_rctd_adj=('rctd_adj_diff', lambda x: int((x > 0).sum())),
        n_neg_rctd_adj=('rctd_adj_diff', lambda x: int((x < 0).sum())),
    )
    v = de_sum[de_sum.resource.eq('Valdeolivas')].set_index('gene_symbol')
    g = de_sum[de_sum.resource.eq('GSE294385')].set_index('gene_symbol')
    sh = v.index.intersection(g.index)
    de_shared = pd.DataFrame({
        'gene_symbol': sh,
        'val_mean_log2fc': v.loc[sh, 'mean_log2fc'].values,
        'val_n_pos_raw': v.loc[sh, 'n_pos_raw'].values,
        'val_n_neg_raw': v.loc[sh, 'n_neg_raw'].values,
        'gse_mean_log2fc': g.loc[sh, 'mean_log2fc'].values,
        'gse_n_pos_raw': g.loc[sh, 'n_pos_raw'].values,
        'gse_n_neg_raw': g.loc[sh, 'n_neg_raw'].values,
        'gse_mean_log2fc_nomusc': g.loc[sh, 'mean_log2fc_nomusc'].values,
        'gse_n_pos_nomusc': g.loc[sh, 'n_pos_nomusc'].values,
        'gse_n_neg_nomusc': g.loc[sh, 'n_neg_nomusc'].values,
        'val_mean_rctd_adj': v.loc[sh, 'mean_rctd_adj_diff'].values,
        'val_n_pos_rctd_adj': v.loc[sh, 'n_pos_rctd_adj'].values,
        'val_n_neg_rctd_adj': v.loc[sh, 'n_neg_rctd_adj'].values,
        'gse_mean_rctd_adj': g.loc[sh, 'mean_rctd_adj_diff'].values,
        'gse_n_pos_rctd_adj': g.loc[sh, 'n_pos_rctd_adj'].values,
        'gse_n_neg_rctd_adj': g.loc[sh, 'n_neg_rctd_adj'].values,
    })
    de_shared['avg_log2fc'] = 0.5 * (de_shared['val_mean_log2fc'] + de_shared['gse_mean_log2fc'])
    de_shared['avg_rctd_adj'] = 0.5 * (de_shared['val_mean_rctd_adj'] + de_shared['gse_mean_rctd_adj'])
    de_shared = de_shared.merge(
        sc_shares[['top_lineage', 'epithelial', 'fibroblast_like', 'smooth_muscle_like', 'endothelial', 'immune']],
        left_on='gene_symbol', right_index=True, how='left'
    ).rename(columns={'epithelial': 'sc_epithelial_share', 'top_lineage': 'sc_top_lineage'})

    q4_pat = q4_df.groupby(['resource', 'patient_id'], as_index=False).median(numeric_only=True)

    for name, df in [
        ('s1_sections_qc_rctd.tsv', s1_df),
        ('q1_section_map_segregation.tsv', q1_df),
        ('q1_patient_method_k.tsv', q1_pat_mk),
        ('q1_resource_method_k.tsv', q1_res_mk),
        ('q2_section_map_similarity.tsv', q2_df),
        ('q2_patient_summary.tsv', q2_pat),
        ('q2_resource_method_k.tsv', q2_res_mk),
        ('q3_tumor_similarity_sections.tsv', q3_sim_df),
        ('q3_tumor_similarity_patients.tsv', q3_sim_pat),
        ('q3_de_shared.tsv', de_shared),
        ('q4_neighborhood_sections.tsv', q4_df),
        ('q4_neighborhood_patients.tsv', q4_pat),
    ]:
        df.to_csv(OUT_DIR / name, sep='\t', index=False, na_rep='NA')

    summary = {
        'script': str(Path(__file__).relative_to(ROOT)),
        'elapsed_sec': round(time.time() - t0, 2),
        'n_sections_total': int(len(s1_df)),
        'n_sections_evaluable': int(s1_df['evaluable'].sum()),
        'n_patients_evaluable': int(s1_df[s1_df['evaluable']]['patient_id'].nunique()),
    }
    (OUT_DIR / 'RUN_SUMMARY.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Completed in {time.time() - t0:.1f}s -> {OUT_DIR}', flush=True)


if __name__ == '__main__':
    main()
