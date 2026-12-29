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


def describe(field, sheet):
    """Definitions for the exported fields. Fail on unrecognized columns."""
    import re
    labels = {
        'resource':'Study cohort', 'patient_id':'Patient identifier within cohort',
        'sample_id':'Tissue section identifier', 'method_id':'Spatial clustering algorithm',
        'K':'Requested number of molecular domains', 'replicate_id':'Seed or graph setting',
        'n_domains_active':'Number of domains containing at least 10 combined band spots',
        'tvd':'Total variation distance between band distributions over domains (0 to 1)',
        'nmi':'Normalized mutual information between domain and band (0 to 1)',
        'ari':'Adjusted Rand index for band and domain labels', 'cramers_v':'Cramér’s V for the band by domain table',
        'n_dist_bins_eq':'Number of physical distance intervals eligible in both bands at Q25',
        'n_tumor':'Tumor spot count', 'n_non_neo_ref':'Non-neoplastic reference spot count',
        'non_neo_ref_raw_label':'Original annotation used for the non-neoplastic reference',
        'gene_symbol':'Gene symbol', 'sc_top_lineage':'Reference lineage with highest mean UMI per cell',
        'avg_log2fc':'Equal-weight mean of the two cohort pseudobulk log₂ fold changes (near versus far)',
        'avg_rctd_adj':'Equal-weight mean of cohort near coefficients adjusted for RNA mixture and log₁₀ UMI (log1p CP10K)',
        'n_registered_spots':'Registered spot count', 'n_annotated_stroma':'Annotated stromal spot count',
        'n_annotated_tumor':'Annotated tumor spot count', 'evaluable':'Both bands qualify for paired analysis',
        'status_note':'Section eligibility detail', 'umi_floor':'Primary target expected UMI per spot (Q25, rounded)',
        'q10_floor':'Alternative target expected UMI per spot (Q10)', 'q25_floor':'Primary expected UMI per retained spot (Q25)',
        'median_ratio':'Near median UMI divided by far median UMI, complete weights',
        'sections':'Contributing section count', 'program':'ECM degradation or colorectal CAF gene set',
        'included':'Gene maps uniquely in both cohorts and is used in the score',
        'n':'Patient count in the cohort correlation', 'rho':'Spearman correlation across patients of score IQR change and residual distance change (both far minus near)',
        'omit_min':'Lowest correlation after omitting one patient', 'omit_max':'Highest correlation after omitting one patient',
        'hvg_retained':'Number of highly variable genes (HVGs) left after excluding the five markers wherever present',
        'retained_genes':'HVG count after excluding both gene sets',
        'distance_delta':'Far minus near median pairwise residual distance excluding both gene sets',
        'cohort_median_without_patient':'Cohort median primary residual distance difference excluding this patient',
        'detected_change':'Near minus far median number of nonzero HVGs after Q25 thinning',
        'detected_relative':'Detection count difference divided by the far median count (fraction)',
        'detected_weighted':'Detection count difference times [ln(1 + 10000 / Q25 floor)]²',
        'rho_far_ring2_nontum_vs_eqdist':'Far spots, Spearman correlation of two-ring non-tumor entropy with Q25 expression radius',
        'rho_far_ring2_rctd_vs_eqdist':'Far spots, Spearman correlation of two-ring mixture distance with Q25 expression radius',
    }
    if field in labels:return labels[field]
    lineages=['epithelial','fibroblast_like','smooth_muscle_like','pericyte_like','enteric_glial','endothelial','immune']
    lin=field.replace('sc_epithelial_share','epithelial')
    if lin in lineages:return 'Fraction of summed lineage mean UMI per cell assigned to '+lin.replace('_',' ')+' in the seven-lineage reference'
    m=re.fullmatch('(val|gse)_(mean|n_pos|n_neg)_(.+)',field)
    if m:
        cohort,stat,key=m.groups()
        what='adjusted spot near coefficient (log1p CP10K)' if 'rctd' in key else 'near versus far pseudobulk log₂ fold change'
        return ('Valdeolivas' if cohort=='val' else 'GSE294385')+' — '+{'mean':'patient mean of ','n_pos':'number of patients with positive ','n_neg':'number of patients with negative '}[stat]+what+(' excluding muscularis' if 'nomusc' in key else '')
    if field.startswith('frac_'):return 'Fraction of active domains classified as '+field[5:-5].replace('_',' ')
    if '_in_' in field and field.endswith('_dom'):
        a,b=field[:-4].split('_in_')
        return 'Fraction of '+a+' spots in '+(b if b=='mixed' else b+'-enriched')+' domains'
    if field.startswith('diff_sim_'):
        target=field[9:].replace('non_neo_ref','non-neoplastic reference').replace('sc_','single-cell profile of ').replace('_lowep',' (epithelial share below 15%)').replace('_eq',' at Q25').replace('_noep',' excluding epithelial genes').replace('_raw',' before thinning')
        return 'Near minus far median Pearson correlation with '+target.replace('_',' ')
    if field.startswith(('diff_corr_', 'diff_dist_')):
        corr=field.startswith('diff_corr_')
        tokens=field.split('_')[2:]
        descriptions={'raw':'before thinning','overall':'all pairs','cross':'between domains','within':'within domains','distmatched':'matched physical distances','eq':'Q25','rctd':'RNA mixture residuals','10seed':'mean over ten seeds','q10':'Q10','nomusc':'excluding muscularis','noep':'before thinning without canonical epithelial genes'}
        return ('Near minus far Pearson correlation' if corr else 'Far minus near Euclidean distance')+' (median pairs, '+', '.join(descriptions[k] for k in tokens)+')'
    if field.startswith('diff_'):
        return 'Far minus near median pairwise residual distance, '+{'spot_approx':'approximate point scaling by √(1 − leverage)','spot_scaled':'point scaling by ridge residual standard deviation factor','pair_scaled':'scaling each pair by its modeled standard deviation factor','separate':'separate band fits','separate_scaled':'separate band fits with pair scaling'}[field[5:]]
    if field.startswith('geomean_ratio_'):return 'Near/far geometric mean UMI ratio, '+{'raw':'band alone','epithelial':'adjusted for epithelial share','mixture':'adjusted for six RNA shares'}[field[14:]]
    m=re.fullmatch('(.+)_(10|15|20)',field)
    if m:
        a,b=m.groups()
        note={'near_below':'Near spot count','far_below':'Far spot count','ratio_below':'Near/far median UMI ratio','eligible':'Qualifying section count','n_near':'Near Q25 spot count','n_far':'Far Q25 spot count','delta':'Far minus near median pairwise residual distance with original fit','refit':'Far minus near median pairwise residual distance after restricted fit','sections_delta':'Qualifying sections for original fit','sections_refit':'Qualifying sections for restricted fit'}
        return note[a]+' with epithelial share below '+b+'%'
    if field.endswith('_iqr_delta'):return 'Far minus near interquartile range of '+field[:-10].upper()+' score'
    for band in ['near','far']:
        if field=='n_'+band+'_stroma':return band.title()+' stromal spot count'
        if field=='n_'+band+'_blocks':return 'Spatial blocks containing '+band+' spots'
        if field==band+'_corr_raw':return 'Median within-band Pearson correlation before thinning, '+band
        if field==band+'_corr_eq':return 'Median within-band Pearson correlation after Q25 thinning, '+band
        if not field.endswith('_'+band):continue
        k=field[:-len(band)-1]
        desc={'n':'Q25 spot count with complete RCTD weights' if sheet.startswith('Spread') else 'Spot count before thinning',
              'med_pdist':'Median physical pair distance (μm)','med_sim_tumor':'Median Pearson correlation with tumor before thinning',
              'med_umi':'Median original UMI count per spot','med_genes':'Median genes detected per spot',
              'n_lowep_eq':'Q25 spots with epithelial RNA below 15%', 'n_eq':'Q25 retained spot count','med_eq_umi':'Median realized UMI count at Q25','n_q10':'Q10 retained spot count',
              'ring2_nontum_raw_ent':'Median non-tumor label entropy within two rings (nats)',
              'ring2_rctd_disp':'Median local two-ring mean pairwise RCTD L1 distance',
              'band_rctd_disp':'Band-wide mean pairwise RCTD L1 distance',
              'c2l_36_disp':'Mean pairwise L1 distance over 36 cell2location subtypes (Valdeolivas only)',
              'eq_dist_cent':'Median Euclidean distance to band centroid at Q25',
              'eq_rctd_dist_cent':'Median Euclidean residual distance to band centroid at Q25',
              'rho':'Spearman correlation of original UMI count with epithelial RNA share',
              'distance':'Median pairwise residual distance excluding both gene sets',
              'leverage':'Median diagonal entry of the pooled ridge hat matrix',
              'detected':'Median nonzero HVG count among 2,000 genes at Q25',
              'level_rho':'Spearman correlation of epithelial share with marker-excluded residual radius',
              'scaled_level_rho':'Spearman correlation of epithelial share with variance-scaled marker-excluded radius',
              'scaled_deviation_rho':'Spearman correlation of absolute epithelial deviation with variance-scaled marker-excluded radius',
              'detected_rho':'Spearman correlation of nonzero HVG count and full residual radius',
              'half1_rho':'Spearman correlation of first-half HVG count and second-half residual radius',
              'half2_rho':'Spearman correlation of second-half HVG count and first-half residual radius'}
        if k.startswith('rctd_'):return band.title()+' mean RCTD RNA share for '+k[5:].replace('_',' ')
        if k in desc:return band.title()+' band — '+desc[k]
        if k.endswith(('_rho','_iqr')):
            name={'ecm':'ECM score','caf':'CAF score','collagen':'collagen score','fibroblast':'FAP/THBS2 score','epithelial':'epithelial RNA share','immune':'immune RNA share'}[k[:-4]]
            return band.title()+' band — '+('interquartile range of '+name if k.endswith('iqr') else 'Spearman correlation of absolute deviation in '+name+' from the band median with residual radius excluding '+('both gene sets' if sheet.startswith('Program') else 'the marker genes'))
    raise KeyError((sheet,field))


def dictionary(sheets):
    rows=[]
    for name,frame in sheets.items():
        if name=='README':continue
        for field in frame:
            rows.append([name,field,describe(field,name)])
    return pd.DataFrame(rows,columns=['Worksheet','Field','Definition'])


def write_formatted_workbook(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    sheets['README'].loc[len(sheets['README'])] = [
        'Column_Dictionary defines each field. Patient summaries use medians over qualifying sections, so spot counts may be fractional. Gene contrasts use within-patient means. Blank estimates are unavailable or ineligible.']
    sheets['Column_Dictionary'] = dictionary(sheets)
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
        if sheet_name == 'README':
            ws.column_dimensions['A'].width = 95
            for row in ws.iter_rows(min_row=2):
                row[0].alignment = Alignment(wrap_text=True, vertical='center')
                ws.row_dimensions[row[0].row].height = 74
        else:
            ws.auto_filter.ref = ws.dimensions
            if sheet_name=='Column_Dictionary':
                for col,width in zip('ABC',[32,43,78]):
                    ws.column_dimensions[col].width=width
                for row in ws.iter_rows(min_row=2):
                    for cell in row:
                        cell.alignment=Alignment(wrap_text=True,vertical='center')
                    ws.row_dimensions[row[0].row].height=50
                ws.freeze_panes='C2'
    wb.save(path)


def main() -> None:
    def variation(name):
        return pd.read_csv(RES_DIR / f'variation_{name}.tsv', sep='\t')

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
            'Table S1. Cohort inventory, exact-hex stromal band eligibility, sequencing depth QC, strict equal-UMI thinning floors (Q25 primary and Q10 sensitivity), and RCTD 7-group cellular shares across all 22 CRC Visium sections (12 patients).',
            'Depth sheets (Fig S3A-B). Ratios compare near to far. Rho denotes the within-band Spearman correlation of original UMI count with epithelial RNA share. Patient values are medians across eligible sections.',
            'Below 10, 15 and 20 refer to epithelial share below these percentages. Ratios compare medians with at least 10 spots per band. Blank cells indicate insufficient coverage. Eligible counts refer to sections.',
            'Geometric mean ratios use log2 UMI models with a band indicator alone, with epithelial share or with six mixture shares. See Supporting Methods.'
        ]}),
        'Section_QC_and_RCTD': s1_df,
        'Depth_Patients': variation('depth_patients'),
        'Depth_Sections': variation('depth_sections'),
    })
    write_formatted_workbook(OUT_TABLES / 'Table_S2.xlsx', {
        'README': pd.DataFrame({'Description': [
            'Spatial Leiden contributed 95 of 102 maps. All three K = 4 runs are absent for M-ST-29 and M-ST-31, and the K = 6 seed 37 run is absent for M-ST-15.',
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
            'The shared gene universe uses symbols. Two Ensembl identifiers for HSPA14 were averaged within each patient. Seven reference shares describe expression across lineage means, not fractions of cells.',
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
            'Table S5. Local 2-ring non-tumor label entropy, 2-ring RCTD dispersion, band-wide RCTD and Valdeolivas 36-subtype cell2location L1 dispersion, and correlations with equal-UMI expression distance-to-centroid.',
            'Spread sheets include model-based residual scaling and detection diagnostics. Level uses the epithelial fraction itself. Detection contrasts use near minus far. The Q25 floor is an expected count.',
            'Spread sheets (Fig S3C-D). Residual distance differences are far minus near. Negative values indicate greater dispersion near tumor. The omission column gives the cohort median after leaving out the named patient.',
            'IQR is the interquartile range of a share or marker score. Marker and mixture deviation correlations relate absolute deviations from each band median to residual distance from its centroid after excluding marker genes. Patient values are section medians.',
            'Epithelial and immune refer to inferred RNA shares. Collagen and fibroblast denote mean log-normalized expression of COL1A1, COL1A2, COL3A1 and of FAP, THBS2, respectively. See Supporting Methods.',
            'Program sheets. ECM refers to Reactome R-HSA-1474228 via MSigDB. CAF refers to the colorectal cancer pan-CAF signature from Viitala et al. (2026), Fig 5. Program_Members indicates unique mapping in both cohorts.',
            'Program distances exclude both sets. Rho relates absolute deviations in mean log-normalized expression to residual distance from the band centroid. Delta means far minus near, calculated before summarizing sections per patient.',
            'Program_Associations gives the within-cohort Spearman correlation of patient IQR deltas with pairwise residual distance deltas. Omit columns give the range after omitting one patient at a time.',
            'Restricted sheets. Numbers 10, 15 and 20 are epithelial RNA percentage cutoffs after thinning. Delta uses the original fit and refit uses the restricted spots. Both use all 2,000 genes. Negative values mean greater near dispersion.',
            'Blank restricted estimates indicate fewer than 10 retained spots in either band or fewer than 30 combined for refitting. Section counts in the patient sheet refer to contributing sections for each estimate.'
        ]}),
        'Patient_Summary': q4_pat,
        'Section_Details': q4_df,
        'Spread_Patients': variation('spread_patients'),
        'Spread_Sections': variation('spread_sections'),
        'Program_Associations': variation('associations'),
        'Program_Patients': variation('program_patients'),
        'Program_Sections': variation('program_sections'),
        'Program_Members': variation('members'),
        'Restricted_Patients': variation('restricted_patients'),
        'Restricted_Sections': variation('restricted_sections'),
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
