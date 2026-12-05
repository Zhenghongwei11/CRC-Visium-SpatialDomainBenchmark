#!/usr/bin/env python3
"""Build formatted Table_S1.xlsx - Table_S5.xlsx from results/crc_stromal_organization/*.tsv."""
from __future__ import annotations

import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / 'results' / 'crc_stromal_organization'
OUT_TABLES = RES_DIR / 'tables'
OUT_TABLES.mkdir(parents=True, exist_ok=True)


def write_formatted_workbook(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    wb = Workbook()
    wb.remove(wb.active)
    hdr_fill = PatternFill(start_color='E8EEF5', end_color='E8EEF5', fill_type='solid')
    hdr_font = Font(name='Calibri', size=10, bold=True)
    body_font = Font(name='Calibri', size=10)
    for sheet_name, df in sheets.items():
        ws = wb.create_sheet(title=sheet_name[:31])
        ws.append(list(df.columns))
        for ci in range(1, len(df.columns) + 1):
            cell = ws.cell(row=1, column=ci)
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
        for row in df.itertuples(index=False, name=None):
            cleaned = [None if pd.isna(v) else (v.item() if hasattr(v, 'item') else v) for v in row]
            ws.append(cleaned)
        for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
            for cell in row:
                cell.font = body_font
        for ci, col in enumerate(df.columns, start=1):
            max_len = max([len(str(col))] + [len(str(v)) for v in df[col].head(100).fillna('')])
            ws.column_dimensions[get_column_letter(ci)].width = min(44, max(12, max_len + 3))
        ws.freeze_panes = 'A2'
    wb.save(path)


def main() -> None:
    s1_df = pd.read_csv(RES_DIR / 's1_sections_qc_rctd.tsv', sep='\t')
    q1_df = pd.read_csv(RES_DIR / 'q1_section_map_segregation.tsv', sep='\t')
    q1_res_mk = pd.read_csv(RES_DIR / 'q1_resource_method_k.tsv', sep='\t')
    q2_df = pd.read_csv(RES_DIR / 'q2_section_map_similarity.tsv', sep='\t')
    q2_pat = pd.read_csv(RES_DIR / 'q2_patient_summary.tsv', sep='\t')
    q2_res_mk = pd.read_csv(RES_DIR / 'q2_resource_method_k.tsv', sep='\t')
    q3_sim_df = pd.read_csv(RES_DIR / 'q3_tumor_similarity_sections.tsv', sep='\t')
    q3_sim_pat = pd.read_csv(RES_DIR / 'q3_tumor_similarity_patients.tsv', sep='\t')
    de_shared = pd.read_csv(RES_DIR / 'q3_de_shared.tsv', sep='\t')
    q4_df = pd.read_csv(RES_DIR / 'q4_neighborhood_sections.tsv', sep='\t')
    q4_pat = pd.read_csv(RES_DIR / 'q4_neighborhood_patients.tsv', sep='\t')

    q1_pat_base = q1_df[q1_df.method_id.ne('pca_kmeans_sweep')].groupby(
        ['resource', 'patient_id', 'sample_id', 'method_id', 'K'], as_index=False
    ).median(numeric_only=True).groupby(
        ['resource', 'patient_id', 'sample_id', 'K'], as_index=False
    ).median(numeric_only=True).groupby(['resource', 'patient_id', 'K'], as_index=False).median(numeric_only=True)

    write_formatted_workbook(OUT_TABLES / 'Table_S1.xlsx', {
        'README': pd.DataFrame({'Description': [
            'Table S1. Cohort inventory, exact-hex stromal band eligibility, sequencing depth QC, strict equal-UMI thinning floors (Q25 primary and Q10 sensitivity), and RCTD 7-group cellular shares across all 22 CRC Visium sections (12 patients).'
        ]}),
        'Section_QC_and_RCTD': s1_df,
    })
    write_formatted_workbook(OUT_TABLES / 'Table_S2.xlsx', {
        'README': pd.DataFrame({'Description': [
            'Table S2. Distribution of tumor-adjacent (near) and distant (far) stromal spots across molecular spatial domains (K=4, 6 archived baseline methods and uniform K=4, 6, 12, 20, 30 PCA k-means sweep) in 17 evaluable sections / 10 patients.'
        ]}),
        'Resource_Method_K': q1_res_mk,
        'Patient_Baseline_K4_K6': q1_pat_base,
        'Section_Map_Details': q1_df,
    })
    write_formatted_workbook(OUT_TABLES / 'Table_S3.xlsx', {
        'README': pd.DataFrame({'Description': [
            'Table S3. Within-band, within-domain, cross-domain, and physical-distance-matched pairwise correlation and Euclidean dispersion comparing raw, strict equal-UMI (Q25 primary, 10-seed Q25 mean, and Q10 90%-retention floor), equal-UMI + RCTD residualized, non-epithelial, and GSE294385 no-muscularis analyses.'
        ]}),
        'Patient_Summary': q2_pat,
        'Resource_Method_K': q2_res_mk,
        'Section_Map_Details': q2_df,
    })
    write_formatted_workbook(OUT_TABLES / 'Table_S4.xlsx', {
        'README': pd.DataFrame({'Description': [
            'Table S4. Similarity of near and far stroma to tumor, cohort-specific non-neoplastic reference tissue (Valdeolivas: non neo epithelium; GSE294385: Non-neoplastic colon), and 7 GSE132465 single-cell lineage profiles (61,508-cell full reference), plus cross-cohort differential expression using strict directional counts (>0 near-up; <0 far-up) and strict non-epithelial filtering (sc_epithelial_share < 0.25 and non-epithelial dominant lineage).'
        ]}),
        'Tumor_Similarity_Patients': q3_sim_pat,
        'Tumor_Similarity_Sections': q3_sim_df,
        'Consistent_Near_Up': de_shared[(de_shared.val_n_pos_raw >= 4) & (de_shared.gse_n_pos_raw >= 4)].sort_values('avg_log2fc', ascending=False),
        'Consistent_Far_Up': de_shared[(de_shared.val_n_neg_raw >= 4) & (de_shared.gse_n_neg_raw >= 4)].sort_values('avg_log2fc', ascending=True),
        'NonEp_RCTD_Adj_Consistent': de_shared[
            (de_shared.sc_epithelial_share < 0.25)
            & de_shared.sc_top_lineage.notna()
            & (de_shared.sc_top_lineage != 'epithelial')
            & (
                ((de_shared.val_n_pos_rctd_adj >= 4) & (de_shared.gse_n_pos_rctd_adj >= 4))
                | ((de_shared.val_n_neg_rctd_adj >= 4) & (de_shared.gse_n_neg_rctd_adj >= 4))
            )
        ].sort_values('avg_rctd_adj', ascending=False),
    })
    write_formatted_workbook(OUT_TABLES / 'Table_S5.xlsx', {
        'README': pd.DataFrame({'Description': [
            'Table S5. Local 2-ring non-tumor label entropy, 2-ring RCTD dispersion, band-wide RCTD and Valdeolivas 36-subtype cell2location L1 dispersion, and correlations with equal-UMI expression distance-to-centroid.'
        ]}),
        'Patient_Summary': q4_pat,
        'Section_Details': q4_df,
    })
    summary = {
        'n_sections_total': int(len(s1_df)),
        'n_sections_evaluable': int(s1_df['evaluable'].sum()),
        'n_patients_evaluable': int(s1_df[s1_df['evaluable']]['patient_id'].nunique()),
        'tables': [f'Table_S{i}.xlsx' for i in range(1, 6)],
    }
    (RES_DIR / 'RUN_SUMMARY.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Wrote Table_S1.xlsx - Table_S5.xlsx to', OUT_TABLES)


if __name__ == '__main__':
    main()
