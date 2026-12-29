#!/usr/bin/env python3
"""Generate Figures 1-4 and S1-S3 for spatial organization of CRC stroma."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / 'results' / 'crc_stromal_organization'
CACHE_DIR = RES_DIR / 'plot_cache'
FIG_DIR = RES_DIR / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.5,
    'axes.titlesize': 9.3,
    'axes.titleweight': 'bold',
    'axes.labelsize': 8.5,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

COL_NEAR = '#D55E00'
COL_FAR = '#0072B2'
COL_TUMOR = '#333333'
COL_OTHER = '#DDDDDD'
COL_VAL = '#009E73'
COL_GSE = '#CC79A7'
COL_EP = '#E69F00'
DOM_PALETTE = ['#43867D', '#9E799E', '#67509B', '#BFA44B', '#708B3B', '#944753', '#a6761d', '#666666']

METHOD_LABELS = {
    'M0_expr_kmeans': 'Expr k-means',
    'M1_spatial_concat_kmeans': 'Coord k-means',
    'M2_spatial_ward': 'Spatial Ward',
    'M3_spatial_leiden': 'Spatial Leiden',
    'M4_spagcn_official': 'SpaGCN',
    'M5_stagate_official': 'STAGATE',
    'M6_bayesspace_official': 'BayesSpace',
    'pca_kmeans_sweep': 'PCA k-means',
}

LIN_SHORT = {
    'fibroblast_like': 'Fib',
    'smooth_muscle_like': 'SM',
    'pericyte_like': 'Peri',
    'endothelial': 'Endo',
    'immune': 'Imm',
    'epithelial': 'Ep',
    'enteric_glial': 'Glia',
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ('png', 'pdf', 'tiff'):
        fig.savefig(FIG_DIR / f'{stem}.{ext}', bbox_inches='tight', dpi=300)
    plt.close(fig)


def plot_spatial_panel(ax, df: pd.DataFrame, col: str, title: str, is_domain: bool = False):
    x = df['array_col'].to_numpy(float) * 0.5
    y = -df['array_row'].to_numpy(float) * (np.sqrt(3) / 2.0)
    if not is_domain:
        for grp, c, s, z in [
            ('other', COL_OTHER, 3.5, 1),
            ('tumor', COL_TUMOR, 5.5, 2),
            ('far', COL_FAR, 7.0, 3),
            ('near', COL_NEAR, 7.0, 4),
        ]:
            m = df[col].eq(grp).to_numpy()
            if m.any():
                ax.scatter(x[m], y[m], c=c, s=s, marker='s' if grp == 'far' else 'o', linewidths=0, zorder=z, rasterized=True)
    else:
        vals = df[col].dropna().unique()
        for i, v in enumerate(sorted(vals)):
            m = df[col].eq(v).to_numpy()
            ax.scatter(x[m], y[m], c=DOM_PALETTE[i % len(DOM_PALETTE)], s=5.0, linewidths=0, rasterized=True)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, pad=4)


def make_fig1(q1_pat_mk: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(11.4, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.30)

    sub_gs = gs[0, 0].subgridspec(1, 2, wspace=0.06)
    ax_a1 = fig.add_subplot(sub_gs[0, 0])
    ax_a2 = fig.add_subplot(sub_gs[0, 1])
    c_a9 = pd.read_csv(CACHE_DIR / 'SN124_A938797_Rep2_spatial_cache.tsv.gz', sep='\t')
    plot_spatial_panel(ax_a1, c_a9, 'band', 'A. A938797 Rep2\nAnatomical bands', is_domain=False)
    plot_spatial_panel(ax_a2, c_a9, 'M5_stagate_official_K6', 'STAGATE (K = 6)\ndomains', is_domain=True)
    leg_a = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COL_TUMOR, markersize=5, label='Tumor'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COL_NEAR, markersize=5, label='Near'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=COL_FAR, markersize=5, label='Far'),
    ]
    ax_a1.legend(handles=leg_a, loc='upper center', bbox_to_anchor=(0.5, -0.02),
                 ncol=3, columnspacing=.7, frameon=False, fontsize=6.5, handletextpad=0.3)

    ax_b = fig.add_subplot(gs[0, 1])
    c_a4 = pd.read_csv(CACHE_DIR / 'SN048_A416371_Rep1_spatial_cache.tsv.gz', sep='\t')
    bars_data = []
    for label, cdf in [('A938797 Rep2', c_a9), ('A416371 Rep1', c_a4)]:
        sub = cdf[cdf['band'].isin(['near', 'far']) & cdf['M5_stagate_official_K6'].notna()].copy()
        ct = pd.crosstab(sub['M5_stagate_official_K6'], sub['band'])
        for b in ('near', 'far'):
            if b not in ct.columns:
                ct[b] = 0
        ct = ct[ct.sum(axis=1) >= 10]
        ct['near_pct'] = ct['near'] / ct['near'].sum() * 100
        ct['far_pct'] = ct['far'] / ct['far'].sum() * 100
        ct = ct.sort_values('near_pct', ascending=False)
        if label == 'A938797 Rep2':
            palette = dict(zip(sorted(cdf.M5_stagate_official_K6.dropna().unique()), DOM_PALETTE))
            ax_a2.legend(handles=[Line2D([],[],marker='o',ls='',color=palette[v],
                                  markersize=5,label=f'D{i+1}') for i,v in enumerate(ct.index)],
                          loc='upper center',bbox_to_anchor=(.5,-.02),ncol=4,frameon=False,
                          columnspacing=.6,handletextpad=.2,fontsize=6.5)
        for idx_d, (_, row) in enumerate(ct.iterrows()):
            bars_data.append((label, f'D{idx_d + 1}', row['near_pct'], row['far_pct']))
    bdf = pd.DataFrame(bars_data, columns=['section', 'dom', 'near_pct', 'far_pct'])
    sec_breaks = np.where(bdf['section'].ne(bdf['section'].shift(1)))[0]
    gap = np.where(np.arange(len(bdf)) >= sec_breaks[1], 1.2, 0.0)
    xpos = np.arange(len(bdf)) + gap
    w = 0.36
    ax_b.bar(xpos - w / 2, bdf['near_pct'], width=w, color=COL_NEAR, label='Near stroma (% of band)')
    ax_b.bar(xpos + w / 2, bdf['far_pct'], width=w, color=COL_FAR, edgecolor='white', linewidth=0.25, hatch='///', label='Far stroma (% of band)')
    ax_b.axvline(sec_breaks[1] + 0.1, color='#999999', linestyle='--', linewidth=0.8)
    ax_b.set_xticks(xpos)
    ax_b.set_xticklabels(bdf['dom'], fontsize=7.5)
    ax_b.set_ylim(0, 66)
    ax_b.set_ylabel('Share of band spots (%)')
    ax_b.set_title('B. Near vs. far across STAGATE K = 6 domains')
    ax_b.legend(loc='upper right', frameon=True, framealpha=0.92, fontsize=7, ncol=2)
    ax_b.text(sec_breaks[1] / 2 - 0.5, 53.5, 'A938797 Rep2\n(partial segregation)', ha='center', fontsize=7.5)
    ax_b.text(sec_breaks[1] + 1.2 + (len(bdf) - sec_breaks[1] - 1) / 2, 53.5, 'A416371 Rep1\n(extensive mixing)', ha='center', fontsize=7.5)

    ax_c = fig.add_subplot(gs[1, 0])
    base_meths = ['M5_stagate_official', 'M0_expr_kmeans', 'M1_spatial_concat_kmeans', 'M6_bayesspace_official', 'M4_spagcn_official', 'M2_spatial_ward', 'M3_spatial_leiden']
    sub_c_k6 = q1_pat_mk[q1_pat_mk['method_id'].isin(base_meths) & (q1_pat_mk['K'] == 6)].copy()
    for i, m in enumerate(base_meths):
        for res, col, off, mk in [('Valdeolivas', COL_VAL, -0.15, 'o'), ('GSE294385', COL_GSE, 0.15, 's')]:
            vals = sub_c_k6[(sub_c_k6['method_id'] == m) & (sub_c_k6['resource'] == res)]['tvd'].to_numpy()
            if len(vals) == 0:
                continue
            ax_c.scatter(vals, np.full_like(vals, i + off), color=col, alpha=0.45, s=22, marker=mk, linewidths=0)
            ax_c.scatter([float(np.median(vals))], [i + off], color=col, edgecolor='black', s=52, marker=mk, zorder=5, linewidth=0.8)
    ax_c.set_yticks(range(len(base_meths)))
    ax_c.set_yticklabels([METHOD_LABELS[m] for m in base_meths])
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 0.8)
    ax_c.set_xlabel('Total variation distance (TVD, K = 6)')
    ax_c.set_title('C. Near–far domain segregation across methods')
    leg_c = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COL_VAL, markeredgecolor='k', markersize=6.5, label='Valdeolivas (n = 5)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=COL_GSE, markeredgecolor='k', markersize=6.5, label='GSE294385 (n = 5)'),
    ]
    ax_c.legend(handles=leg_c, loc='upper center', bbox_to_anchor=(0.5, -0.15),
                ncol=2, frameon=False)

    ax_d = fig.add_subplot(gs[1, 1])
    k_df = q1_pat_mk[q1_pat_mk['method_id'].eq('pca_kmeans_sweep')].copy()
    k_vals = [4, 6, 12, 20, 30]
    for res, col, mk in [('Valdeolivas', COL_VAL, 'o'), ('GSE294385', COL_GSE, 's')]:
        sub_r = k_df[k_df['resource'] == res]
        med_tvd = [sub_r[sub_r['K'] == k]['tvd'].median() for k in k_vals]
        med_mix = [0.5 * (sub_r[sub_r['K'] == k]['near_in_mixed_dom'].median() + sub_r[sub_r['K'] == k]['far_in_mixed_dom'].median()) for k in k_vals]
        ax_d.plot(k_vals, med_tvd, color=col, marker=mk, linewidth=1.8, markersize=5.5, label=f'{res} TVD')
        ax_d.plot(k_vals, med_mix, color=col, marker=mk, linestyle='--', linewidth=1.4, markersize=4.5, alpha=0.85, label=f'{res} mixed share')
    ax_d.set_xticks(k_vals)
    ax_d.set_ylim(0, 0.96)
    ax_d.set_xlabel('Requested number of domains (PCA k-means K)')
    ax_d.set_ylabel('Patient median proportion / TVD')
    ax_d.set_title('D. Segregation vs. mixed-domain share across K')
    ax_d.legend(loc='upper right', frameon=True, framealpha=0.92, fontsize=6.8, ncol=2)

    save_fig(fig, 'figure1')


def make_fig2(s1_df: pd.DataFrame, q2_pat: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.3),
                             gridspec_kw={'width_ratios': [1.28, 1, 1]})
    plt.subplots_adjust(wspace=0.40)

    # Panel A: Pearson correlation difference (Near - Far) raw vs strict equal-UMI
    ax = axes[0]
    metrics_a = [
        ('diff_corr_overall_raw', 'Overall\n(raw)'),
        ('diff_corr_overall_eq', 'Overall\n(eq-UMI)'),
        ('diff_corr_cross_raw', 'Cross-dom\n(raw)'),
        ('diff_corr_cross_eq', 'Cross-dom\n(eq-UMI)'),
        ('diff_corr_distmatched_eq', 'Dist-matched\n(eq-UMI)'),
    ]
    for xi, (col, _) in enumerate(metrics_a):
        for res, rcol, off, mk in [('Valdeolivas', COL_VAL, -0.15, 'o'), ('GSE294385', COL_GSE, 0.15, 's')]:
            vals = q2_pat[q2_pat['resource'] == res][col].dropna().to_numpy()
            ax.scatter(np.full_like(vals, xi + off), vals, color=rcol, alpha=0.55, s=24, marker=mk, linewidths=0)
            ax.scatter([xi + off], [np.median(vals)], color=rcol, edgecolor='k', s=54, marker=mk, zorder=5, linewidth=0.8)
    ax.axhline(0, color='#555555', linestyle='--', linewidth=0.9)
    ax.set_xticks(range(len(metrics_a)))
    ax.set_xticklabels([m[1] for m in metrics_a], fontsize=7.2)
    ax.set_ylabel('Near − Far median Pearson r')
    ax.set_title('A. Correlation before and after thinning')

    # Panel B: Cross-domain Euclidean dispersion (Far - Near): raw -> strict equal-UMI -> equal-UMI + RCTD
    ax = axes[1]
    metrics_b = [
        ('diff_dist_cross_raw', 'Cross-dom\n(raw)'),
        ('diff_dist_cross_eq', 'Cross-dom\n(equal-UMI)'),
        ('diff_dist_cross_eq_rctd', 'Cross-dom\n(eq-UMI + RCTD)'),
    ]
    for res, rcol, off, mk in [('Valdeolivas', COL_VAL, -0.15, 'o'), ('GSE294385', COL_GSE, 0.15, 's')]:
        sub_p = q2_pat[q2_pat['resource'] == res]
        for _, row in sub_p.iterrows():
            ys = [row[m[0]] for m in metrics_b]
            ax.plot(np.arange(len(metrics_b)) + off, ys, color=rcol, alpha=0.35, linewidth=1.0)
            ax.scatter(np.arange(len(metrics_b)) + off, ys, color=rcol, alpha=0.65, s=22, marker=mk, linewidths=0)
        meds = [sub_p[m[0]].median() for m in metrics_b]
        ax.plot(np.arange(len(metrics_b)) + off, meds, color=rcol, linewidth=2.0, zorder=4)
        ax.scatter(np.arange(len(metrics_b)) + off, meds, color=rcol, edgecolor='k', s=54, marker=mk, zorder=5, linewidth=0.8, label=f'{res} (n = 5)')
    ax.axhline(0, color='#555555', linestyle='--', linewidth=0.9)
    ax.set_xticks(range(len(metrics_b)))
    ax.set_xticklabels([m[1] for m in metrics_b], fontsize=7.2)
    ax.set_ylabel('Far − Near median Euclidean distance')
    ax.set_title('B. Cross-domain dispersion reverses')
    ax.legend(loc='upper right', frameon=True, framealpha=0.92)

    # Panel C: Section-level UMI depth & RCTD epithelial imbalance
    ax = axes[2]
    se = s1_df[s1_df['evaluable']].copy()
    umi_ratio = np.log2(se['med_umi_near'] / se['med_umi_far'])
    ep_diff = se['rctd_epithelial_near'] - se['rctd_epithelial_far']
    for res, rcol, mk in [('Valdeolivas', COL_VAL, 'o'), ('GSE294385', COL_GSE, 's')]:
        m = se['resource'].eq(res)
        ax.scatter(umi_ratio[m], ep_diff[m], color=rcol, marker=mk, edgecolor='k', linewidth=0.6, s=42, label=f'{res} (sections)')
    ax.axvline(0, color='#888888', linestyle='--', linewidth=0.8)
    ax.axhline(0, color='#888888', linestyle='--', linewidth=0.8)
    ax.set_xlabel('log2(Near / Far median UMI)')
    ax.set_ylabel('Near − Far RCTD epithelial share')
    ax.set_title('C. Depth & epithelial imbalance')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), frameon=False)

    save_fig(fig, 'figure2')


def make_fig3(q3_sim_pat: pd.DataFrame, de_shared: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(12.4, 4.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, 1.15], wspace=0.40)

    # Panel A: Equal-UMI correlation to tumor & cohort-specific non-neoplastic reference
    ax_a = fig.add_subplot(gs[0, 0])
    cats = [
        ('diff_sim_tumor_eq', 'Tumor\n(eq-UMI)'),
        ('diff_sim_tumor_eq_noep', 'Tumor\n(no ep genes)'),
        ('diff_sim_tumor_lowep_eq', 'Tumor\n(ep < 0.15)'),
        ('diff_sim_non_neo_ref_eq', 'Non-neo. ref.\n(eq-UMI)'),
    ]
    for xi, (col, _) in enumerate(cats):
        for res, rcol, off, mk in [('Valdeolivas', COL_VAL, -0.15, 'o'), ('GSE294385', COL_GSE, 0.15, 's')]:
            vals = q3_sim_pat[q3_sim_pat['resource'] == res][col].dropna().to_numpy()
            if len(vals) == 0:
                continue
            ax_a.scatter(np.full_like(vals, xi + off), vals, color=rcol, alpha=0.55, s=26, marker=mk, linewidths=0)
            ax_a.scatter([xi + off], [np.median(vals)], color=rcol, edgecolor='k', s=54, marker=mk, zorder=5, linewidth=0.8)
    ax_a.axhline(0, color='#555555', linestyle='--', linewidth=0.9)
    ax_a.set_xticks(range(len(cats)))
    ax_a.set_xticklabels([c[1] for c in cats], fontsize=7.0)
    ax_a.set_ylabel('Near − Far correlation (equal-UMI)')
    ax_a.set_title('A. Similarity to tumor & non-neo. ref.')
    leg_a = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COL_VAL, markeredgecolor='k', markersize=6, label='Valdeolivas'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=COL_GSE, markeredgecolor='k', markersize=6, label='GSE294385'),
    ]
    ax_a.legend(handles=leg_a, loc='upper right', frameon=True, framealpha=0.92)

    # Panel B: Cross-cohort DE scatter colored by single-cell lineage (mapped ep, mapped non-ep, unmapped separate)
    ax_b = fig.add_subplot(gs[0, 1])
    x = de_shared['val_mean_log2fc'].to_numpy()
    y = de_shared['gse_mean_log2fc'].to_numpy()
    near_cons = (de_shared['val_n_pos_raw'] >= 4) & (de_shared['gse_n_pos_raw'] >= 4)
    far_cons = (de_shared['val_n_neg_raw'] >= 4) & (de_shared['gse_n_neg_raw'] >= 4)
    mapped = de_shared['sc_top_lineage'].notna().to_numpy()
    is_ep = de_shared['sc_top_lineage'].eq('epithelial').to_numpy()
    near_ep = near_cons & mapped & is_ep
    near_nonep = near_cons & mapped & (~is_ep)
    far_nonep = far_cons & mapped & (~is_ep)
    far_ep = far_cons & mapped & is_ep
    cons_unmapped = (near_cons | far_cons) & (~mapped)
    other = ~(near_cons | far_cons)

    ax_b.scatter(x[other], y[other], c='#DDDDDD', s=4, alpha=0.45, linewidths=0, rasterized=True)
    ax_b.scatter(x[cons_unmapped], y[cons_unmapped], c='#888888', s=6, alpha=0.55, linewidths=0, label=f'Unclassified ({int(cons_unmapped.sum())})', rasterized=True)
    ax_b.scatter(x[near_ep], y[near_ep], c=COL_EP, s=8, alpha=0.65, linewidths=0, label=f'Near-up: ep ({int(near_ep.sum())})', rasterized=True)
    ax_b.scatter(x[near_nonep], y[near_nonep], c=COL_NEAR, s=11, alpha=0.9, linewidths=0, label=f'Near-up: non-ep ({int(near_nonep.sum())})', rasterized=True)
    ax_b.scatter(x[far_nonep], y[far_nonep], c=COL_FAR, s=8, alpha=0.75, linewidths=0, label=f'Far-up: non-ep ({int(far_nonep.sum())})', rasterized=True)
    ax_b.scatter(x[far_ep], y[far_ep], c='#88CCEE', s=7, alpha=0.65, linewidths=0, label=f'Far-up: ep ({int(far_ep.sum())})', rasterized=True)
    ax_b.axhline(0, color='#555555', linewidth=0.7, linestyle='--')
    ax_b.axvline(0, color='#555555', linewidth=0.7, linestyle='--')

    label_offsets = {
        'VIL1': (-0.07, 0.25, 'right'),
        'EPCAM': (0.07, 0.08, 'left'),
        'MMP11': (0.08, -0.05, 'left'),
        'TINAGL1': (0.08, -0.18, 'left'),
        'ACTA2': (0.06, 0.16, 'left'),
        'CXCL12': (0.06, -0.22, 'left'),
        'SFRP2': (-0.06, 0.24, 'right'),
        'DES': (-0.07, 0.14, 'right'),
        'FGF7': (-0.08, -0.04, 'right'),
        'FOLR2': (-0.06, -0.24, 'right'),
        'CLU': (-0.07, 0.04, 'right'),
        'CCL21': (-0.07, -0.06, 'right'),
    }
    for gname, (dx, dy, ha) in label_offsets.items():
        row = de_shared[de_shared['gene_symbol'] == gname]
        if row.empty:
            continue
        gx, gy = float(row['val_mean_log2fc'].iloc[0]), float(row['gse_mean_log2fc'].iloc[0])
        ax_b.scatter([gx], [gy], facecolor='none', edgecolor='black', s=28, linewidth=0.8, zorder=6)
        ax_b.annotate(
            gname, xy=(gx, gy), xytext=(gx + dx, gy + dy),
            fontsize=6.4, fontweight='bold', ha=ha, va='center',
            arrowprops=dict(arrowstyle='-', color='#555555', lw=0.5, shrinkA=0, shrinkB=2),
        )
    ax_b.set_xlim(-1.45, 1.25)
    ax_b.set_ylim(-2.25, 3.25)
    ax_b.set_xlabel('Valdeolivas mean log2FC (Near / Far)')
    ax_b.set_ylabel('GSE294385 mean log2FC (Near / Far)')
    ax_b.set_title('B. Lineage asymmetry in regional DE')
    ax_b.legend(loc='upper left', frameon=True, framealpha=0.92, fontsize=6.4)

    # Panel C: Strictly NON-EPITHELIAL (sc_epithelial_share < 0.25 & non-epithelial dominant lineage) RCTD-adjusted programs
    ax_c = fig.add_subplot(gs[0, 2])
    nonep = de_shared[(de_shared['sc_epithelial_share'] < 0.25) & de_shared['sc_top_lineage'].notna() & (de_shared['sc_top_lineage'] != 'epithelial')].copy()
    top_up = nonep[(nonep['val_n_pos_rctd_adj'] >= 4) & (nonep['gse_n_pos_rctd_adj'] >= 4)].sort_values('avg_rctd_adj', ascending=False).head(8)
    top_dn = nonep[(nonep['val_n_neg_rctd_adj'] >= 4) & (nonep['gse_n_neg_rctd_adj'] >= 4)].sort_values('avg_rctd_adj', ascending=True).head(8)
    sel = pd.concat([top_up, top_dn.iloc[::-1]], ignore_index=True)
    y_i = np.arange(len(sel))
    ax_c.barh(y_i - 0.17, sel['val_mean_rctd_adj'], height=0.33, color=COL_VAL, label='Valdeolivas (n=5)')
    ax_c.barh(y_i + 0.17, sel['gse_mean_rctd_adj'], height=0.33, color=COL_GSE, label='GSE294385 (n=5)')
    ax_c.axvline(0, color='#555555', linewidth=0.8)
    ylabels = [f"{r['gene_symbol']} [{LIN_SHORT.get(r['sc_top_lineage'], '?')}]" for _, r in sel.iterrows()]
    ax_c.set_yticks(y_i)
    ax_c.set_yticklabels(ylabels, fontsize=6.8)
    ax_c.invert_yaxis()
    ax_c.set_xlabel('RCTD-adjusted Near − Far (log1p-CP10K)')
    ax_c.set_title('C. Non-epithelial stromal programs')
    ax_c.legend(loc='upper left', frameon=True, framealpha=0.92, fontsize=6.8)

    save_fig(fig, 'figure3')


def make_fig4(q4_pat: pd.DataFrame, q2_pat: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.8))
    plt.subplots_adjust(hspace=0.38, wspace=0.34)

    # Panel A: 2-ring non-tumor tissue label entropy
    ax = axes[0, 0]
    for res, col, mk in [('Valdeolivas', COL_VAL, 'o'), ('GSE294385', COL_GSE, 's')]:
        sub = q4_pat[q4_pat['resource'] == res]
        for _, r in sub.iterrows():
            ax.plot([0, 1], [r['ring2_nontum_raw_ent_near'], r['ring2_nontum_raw_ent_far']], color=col, alpha=0.55, linewidth=1.3)
            ax.scatter([0, 1], [r['ring2_nontum_raw_ent_near'], r['ring2_nontum_raw_ent_far']], color=col, marker=mk, s=34, edgecolor='k', linewidth=0.5, zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Near stroma', 'Far stroma'])
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel('2-ring non-tumor label entropy')
    ax.set_title('A. Non-tumor neighborhood label diversity')
    leg_p = [
        Line2D([0], [0], color=COL_VAL, marker='o', markeredgecolor='k', markersize=6, label='Valdeolivas (n = 5)'),
        Line2D([0], [0], color=COL_GSE, marker='s', markeredgecolor='k', markersize=6, label='GSE294385 (n = 5)'),
    ]
    ax.legend(handles=leg_p, loc='lower right', frameon=True, framealpha=0.92)

    # Panel B: Cellular composition dispersion (cell2location 36 subtypes & RCTD 7 groups)
    ax = axes[0, 1]
    val = q4_pat[q4_pat['resource'] == 'Valdeolivas']
    gse = q4_pat[q4_pat['resource'] == 'GSE294385']
    for _, r in val.iterrows():
        ax.plot([0, 1], [r['c2l_36_disp_near'], r['c2l_36_disp_far']], color=COL_VAL, alpha=0.65, linewidth=1.4)
        ax.scatter([0, 1], [r['c2l_36_disp_near'], r['c2l_36_disp_far']], color=COL_VAL, marker='o', s=34, edgecolor='k', linewidth=0.5, zorder=4)
        ax.plot([1.95, 2.95], [r['band_rctd_disp_near'], r['band_rctd_disp_far']], color=COL_VAL, alpha=0.55, linewidth=1.2)
        ax.scatter([1.95, 2.95], [r['band_rctd_disp_near'], r['band_rctd_disp_far']], color=COL_VAL, marker='o', s=30, edgecolor='k', linewidth=0.5, zorder=4)
    for _, r in gse.iterrows():
        ax.plot([2.25, 3.25], [r['band_rctd_disp_near'], r['band_rctd_disp_far']], color=COL_GSE, alpha=0.60, linewidth=1.2)
        ax.scatter([2.25, 3.25], [r['band_rctd_disp_near'], r['band_rctd_disp_far']], color=COL_GSE, marker='s', s=30, edgecolor='k', linewidth=0.5, zorder=4)
    ax.set_xticks([0, 1, 2.1, 3.1])
    ax.set_xticklabels(['Near\n(cell2location\n36 subtypes)', 'Far\n(cell2location\n36 subtypes)', 'Near\n(RCTD\n7 groups)', 'Far\n(RCTD\n7 groups)'])
    ax.set_ylabel('Mean pairwise L1 composition distance')
    ax.set_title('B. Spot cellular mixture dispersion')
    ax.legend(handles=leg_p, loc='lower left', frameon=True, framealpha=0.92)

    # Panel C: Within-Far Spearman rho vs equal-UMI expression distance-to-centroid
    ax = axes[1, 0]
    for xi, (col, _) in enumerate([
        ('rho_far_ring2_nontum_vs_eqdist', '2-ring non-tumor\nlabel entropy'),
        ('rho_far_ring2_rctd_vs_eqdist', '2-ring RCTD\ndispersion'),
    ]):
        for res, rcol, off, mk in [('Valdeolivas', COL_VAL, -0.15, 'o'), ('GSE294385', COL_GSE, 0.15, 's')]:
            vals = q4_pat[q4_pat['resource'] == res][col].dropna().to_numpy()
            ax.scatter(np.full_like(vals, xi + off), vals, color=rcol, alpha=0.55, s=28, marker=mk, linewidths=0)
            ax.scatter([xi + off], [np.median(vals)], color=rcol, edgecolor='k', s=58, marker=mk, zorder=5, linewidth=0.8)
    ax.axhline(0, color='#555555', linestyle='--', linewidth=0.9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['2-ring non-tumor\nlabel entropy', '2-ring RCTD\ndispersion'])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel('Spearman ρ with equal-UMI spread')
    ax.set_title('C. Neighborhood diversity vs. equal-UMI spread')

    # Panel D: Equal-UMI & physical-distance-matched dispersion (Far - Near)
    ax = axes[1, 1]
    cols_d = [
        ('diff_dist_overall_eq', 'Equal UMI\n(all pairs)'),
        ('diff_dist_distmatched_eq', 'Equal UMI\n(distance matched)'),
        ('diff_dist_distmatched_eq_rctd', 'Equal UMI + RCTD\n(distance matched)'),
    ]
    for res, rcol, off, mk in [('Valdeolivas', COL_VAL, -0.14, 'o'), ('GSE294385', COL_GSE, 0.14, 's')]:
        sub = q2_pat[q2_pat['resource'] == res]
        for _, r in sub.iterrows():
            ys = [r[c[0]] for c in cols_d]
            ax.plot(np.arange(len(cols_d)) + off, ys, color=rcol, alpha=0.4, linewidth=1.1)
            ax.scatter(np.arange(len(cols_d)) + off, ys, color=rcol, marker=mk, s=26, alpha=0.75)
        meds = [sub[c[0]].median() for c in cols_d]
        ax.plot(np.arange(len(cols_d)) + off, meds, color=rcol, linewidth=2.2, zorder=4)
        ax.scatter(np.arange(len(cols_d)) + off, meds, color=rcol, edgecolor='k', s=58, marker=mk, zorder=5, linewidth=0.8, label=res)
    ax.axhline(0, color='#555555', linestyle='--', linewidth=0.9)
    ax.set_xticks(range(len(cols_d)))
    ax.set_xticklabels([c[1] for c in cols_d], fontsize=7.2)
    ax.set_ylabel('Far − Near median Euclidean distance')
    ax.set_title('D. Dispersion at matched depth & distance')
    ax.legend(loc='center right', frameon=True, framealpha=0.92)

    save_fig(fig, 'figure4')


def make_figS1(q1_pat_mk: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(12.2, 7.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.6, 1.3], hspace=0.38, wspace=0.36)

    for col_i, (sid, title_s) in enumerate([
        ('SN048_A416371_Rep1', 'Valdeolivas A416371 Rep1'),
        ('M-ST-29', 'GSE294385 Patient11 M-ST-29'),
        ('M-ST-15', 'GSE294385 Patient6 M-ST-15'),
    ]):
        sub_gs = gs[0, col_i].subgridspec(1, 2, wspace=0.06)
        cdf = pd.read_csv(CACHE_DIR / f'{sid}_spatial_cache.tsv.gz', sep='\t')
        ax1 = fig.add_subplot(sub_gs[0, 0])
        ax2 = fig.add_subplot(sub_gs[0, 1])
        plot_spatial_panel(ax1, cdf, 'band', 'Bands', is_domain=False)
        plot_spatial_panel(ax2, cdf, 'M5_stagate_official_K6', 'STAGATE (K=6)', is_domain=True)
        pos1 = ax1.get_position()
        pos2 = ax2.get_position()
        fig.text(0.5 * (pos1.x0 + pos2.x1), pos1.y1 + 0.032, title_s, ha='center', va='bottom', fontsize=9.2, fontweight='bold')

    base_meths = ['M5_stagate_official', 'M0_expr_kmeans', 'M1_spatial_concat_kmeans', 'M6_bayesspace_official', 'M4_spagcn_official', 'M2_spatial_ward', 'M3_spatial_leiden']
    sub = q1_pat_mk[q1_pat_mk['method_id'].isin(base_meths) & q1_pat_mk['K'].isin([4, 6])]
    for idx_m, (metric, xlabel, panel_title) in enumerate([
        ('nmi', 'Normalized mutual information (NMI)', 'NMI across methods'),
        ('cramers_v', "Cramér’s V", "Cramér’s V across methods"),
        ('near_in_mixed_dom', 'Fraction of near spots in mixed domains', 'Near spots in mixed domains'),
    ]):
        ax = fig.add_subplot(gs[1, idx_m])
        centers, names = [], []
        for i,m in enumerate(base_meths):
            if i:
                ax.axhline(2*i-.5,lw=.55,color='#e0e0e0',zorder=0)
            for k in (4,6):
                y = 2*i+int(k==6)
                centers.append(y)
                names.append((METHOD_LABELS[m]+'  ' if idx_m==0 and k==4 else '')+f'K = {k}')
                for res,col,off,mk in [('Valdeolivas',COL_VAL,-.18,'o'),('GSE294385',COL_GSE,.18,'s')]:
                    vals=sub.loc[(sub.method_id==m)&(sub.resource==res)&(sub.K==k),metric].dropna()
                    if vals.empty:
                        continue
                    ax.scatter(vals,np.full(len(vals),y+off),color=col,alpha=.46,s=12,marker=mk,linewidths=0)
                    ax.scatter(np.median(vals),y+off,color=col,edgecolor='k',s=28,marker=mk,zorder=5,linewidths=.65)
        ax.set_yticks(centers,names,fontsize=7.1)
        ax.set_ylim(len(names)-.5,-.5)
        ax.set_xlabel(xlabel)
        ax.set_title(panel_title)
    for ypos,group in [(.617,[('o',COL_NEAR,'Near stroma'),('s',COL_FAR,'Far stroma'),('o',COL_TUMOR,'Tumor')]),
                       (.025,[('o',COL_VAL,'Valdeolivas'),('s',COL_GSE,'GSE294385')])]:
        fig.legend(handles=[Line2D([],[],marker=m,color=col,ls='',label=t) for m,col,t in group],
                   loc='center',bbox_to_anchor=(.5,ypos),ncol=len(group),frameon=False,fontsize=8.5)
    save_fig(fig, 'figureS1')


def make_figS2(q2_pat: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0))
    plt.subplots_adjust(wspace=0.38)

    # Panel A: Non-epithelial gene sensitivity on raw Pearson r
    ax = axes[0]
    for res, rcol, off, mk in [('Valdeolivas', COL_VAL, -0.15, 'o'), ('GSE294385', COL_GSE, 0.15, 's')]:
        sub = q2_pat[q2_pat['resource'] == res]
        for xi, col in enumerate(['diff_corr_overall_raw', 'diff_corr_overall_noep', 'diff_corr_cross_raw', 'diff_corr_cross_noep']):
            vals = sub[col].to_numpy()
            ax.scatter(np.full_like(vals, xi + off), vals, color=rcol, alpha=0.5, s=24, marker=mk, linewidths=0)
            ax.scatter([xi + off], [np.median(vals)], color=rcol, edgecolor='k', s=52, marker=mk, zorder=5, linewidth=0.7)
    ax.axhline(0, color='#666666', linestyle='--', linewidth=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(['Overall\n(raw)', 'Overall\n(no ep)', 'Cross-dom\n(raw)', 'Cross-dom\n(no ep)'], fontsize=7.2)
    ax.set_ylabel('Near − Far median Pearson r')
    ax.set_title('A. Canonical epithelial gene sensitivity')

    # Panel B: GSE294385 no-muscularis sensitivity under strict equal-UMI
    ax = axes[1]
    gse = q2_pat[q2_pat['resource'] == 'GSE294385']
    dist_pairs = [
        ('diff_dist_overall_eq', 'All\n(eq-UMI)'),
        ('diff_dist_overall_nomusc_eq', 'No musc.\n(eq-UMI)'),
        ('diff_dist_cross_eq_rctd', 'All\n(eq+RCTD)'),
        ('diff_dist_cross_nomusc_eq_rctd', 'No musc.\n(eq+RCTD)'),
    ]
    for xi, (col, _) in enumerate(dist_pairs):
        vals = gse[col].dropna().to_numpy()
        ax.scatter(np.full_like(vals, xi), vals, color=COL_GSE, alpha=0.6, s=28, marker='s', linewidths=0)
        ax.scatter([xi], [np.median(vals)], color=COL_GSE, edgecolor='k', s=58, marker='s', zorder=5, linewidth=0.8)
    ax.axhline(0, color='#666666', linestyle='--', linewidth=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels([d[1] for d in dist_pairs], fontsize=7.2)
    ax.set_ylabel('Far − Near median Euclidean distance')
    ax.set_title('B. GSE294385 excluding muscularis')

    # Panel C: Physical pairwise separation (um) between near vs far spots
    ax = axes[2]
    for res, rcol, mk in [('Valdeolivas', COL_VAL, 'o'), ('GSE294385', COL_GSE, 's')]:
        sub = q2_pat[q2_pat['resource'] == res]
        for _, r in sub.iterrows():
            ax.plot([0, 1], [r['med_pdist_near'], r['med_pdist_far']], color=rcol, alpha=0.6, linewidth=1.3)
            ax.scatter([0, 1], [r['med_pdist_near'], r['med_pdist_far']], color=rcol, marker=mk, s=34, edgecolor='k', linewidth=0.5, zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Near–Near pairs', 'Far–Far pairs'])
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel('Median pairwise distance (μm)')
    ax.set_title('C. Spatial span of near vs. far bands')
    leg_c = [
        Line2D([0], [0], color=COL_VAL, marker='o', markeredgecolor='k', markersize=6, label='Valdeolivas'),
        Line2D([0], [0], color=COL_GSE, marker='s', markeredgecolor='k', markersize=6, label='GSE294385'),
    ]
    ax.legend(handles=leg_c, loc='upper right', frameon=True, framealpha=0.92)

    save_fig(fig, 'figureS2')


def make_figS3():
    def read(name):
        return pd.read_csv(RES_DIR / f'variation_{name}.tsv', sep='\t')

    dp, sp, ss = map(read, ['depth_patients','spread_patients','spread_sections'])
    fig,grid=plt.subplots(2,2,figsize=(11.8,8.6),gridspec_kw={'height_ratios':[1,1.22]})
    fig.subplots_adjust(hspace=.39,wspace=.27,bottom=.2,left=.08,right=.985,top=.95)
    keys=[('Valdeolivas',COL_VAL,'o'),('GSE294385',COL_GSE,'s')]
    a,b,c,d=grid.flat
    for ax,title,null in zip(grid.flat,['A. UMI count and epithelial RNA share',
             'B. Near-to-far UMI ratio','C. Residual dispersion by section',
             'D. Absolute deviations and residual radius'],[0,1,0,0]):
        ax.set_title(title,pad=9)
        ax.axhline(null,lw=.85,color='#676e73',ls='--',zorder=0)
    ticks,labels=[],[]
    for j,(group,col,mk) in enumerate(keys):
        for ax,columns in [(a,['rho_near','rho_far']),
                      (b,['geomean_ratio_raw','geomean_ratio_epithelial','geomean_ratio_mixture'])]:
            xx=np.arange(len(columns))+(j-.5)*.28
            series=dp.loc[dp.resource==group,columns]
            for values in series.values:
                ax.plot(xx,values,marker=mk,ms=5,color=col,alpha=.52,lw=1)
            ax.scatter(xx,series.median(),s=56,color=col,edgecolor='black',marker=mk,lw=.85,zorder=4)
            ax.set_xlim(-.48,len(columns)-.52)
        section=ss.loc[ss.resource==group].sort_values(['patient_id','sample_id'])
        xx=np.arange(len(section))+j*10
        ticks.extend(xx)
        for row in section.itertuples():
            if j:
                labels.append(row.patient_id.replace('Patient','P')+' / '+row.sample_id)
            else:
                labels.append(row.patient_id+' / '+row.sample_id.split('_')[2])
        c.scatter(xx,section.diff_dist_overall_eq_rctd,color=col,marker=mk,s=33,zorder=3)
        idx=section.sample_id.eq('M-ST-30').to_numpy()
        if idx.any():
            c.annotate('M-ST-30',xy=(xx[idx][0],section.diff_dist_overall_eq_rctd.values[idx][0]),
                       xytext=(-8,16),textcoords='offset points',ha='center',fontsize=8,weight='bold',
                       arrowprops=dict(arrowstyle='-',lw=.8,color='#555555'))
        for i,name in enumerate(['epithelial','immune','collagen','fibroblast']):
            for k,band in enumerate(['near','far']):
                values=sp.loc[sp.resource==group,f'{name}_rho_{band}'].dropna()
                pos=2.55*i+k+(j-.5)*.37
                d.scatter(pos+np.linspace(-.11,.11,len(values)),values,color=col,marker=mk,s=23,alpha=.75,lw=0)
                d.hlines(values.median(),pos-.155,pos+.155,color='black',lw=1.6,zorder=4)
    a.set_xticks([0,1],['Near','Far'])
    a.set_ylabel('Within-band Spearman ρ')
    b.set_xticks([0,1,2],['Unadjusted','Epithelial share','Six RNA shares'])
    b.set_ylabel('Geometric mean UMI ratio')
    c.set_xticks(ticks,labels,rotation=70,ha='right',fontsize=7.3)
    c.set_ylabel('Median residual distance (far − near)')
    c.set_ylim(-3.45,.64)
    c.axvline(9,color='#cccccc',lw=.8)
    d.set_ylabel('Within-band Spearman ρ')
    d.set_xticks([2.55*i+k for i in range(4) for k in range(2)],['Near','Far']*4)
    for i,lab in enumerate(['Epithelial','Immune','Collagen','FAP / THBS2']):
        d.text(2.55*i+.5,-.13,lab,transform=d.get_xaxis_transform(),ha='center',fontsize=8.3,weight='bold')
        if i<3:
            d.axvline(2.55*i+1.775,lw=.7,color='#dddddd',zorder=0)
    fig.legend(handles=[Line2D([],[],marker=m,ls='',color=col,label=g) for g,col,m in keys]+
               [Line2D([],[],color='black',lw=1.6,label='Median in D')],
               loc='lower center',bbox_to_anchor=(.5,.015),frameon=False,ncol=3,fontsize=9)
    save_fig(fig, 'figureS3')


def main() -> None:
    s1_df = pd.read_csv(RES_DIR / 's1_sections_qc_rctd.tsv', sep='\t')
    q1_pat_mk = pd.read_csv(RES_DIR / 'q1_patient_method_k.tsv', sep='\t')
    q2_pat = pd.read_csv(RES_DIR / 'q2_patient_summary.tsv', sep='\t')
    q3_sim_pat = pd.read_csv(RES_DIR / 'q3_tumor_similarity_patients.tsv', sep='\t')
    de_shared = pd.read_csv(RES_DIR / 'q3_de_shared.tsv', sep='\t')
    q4_pat = pd.read_csv(RES_DIR / 'q4_neighborhood_patients.tsv', sep='\t')

    make_fig1(q1_pat_mk)
    make_fig2(s1_df, q2_pat)
    make_fig3(q3_sim_pat, de_shared)
    make_fig4(q4_pat, q2_pat)
    make_figS1(q1_pat_mk)
    make_figS2(q2_pat)
    make_figS3()
    print('Generated figure1-figure4 and figureS1-figureS3 in', FIG_DIR)


if __name__ == '__main__':
    main()
