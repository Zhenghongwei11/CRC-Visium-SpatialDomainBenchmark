"""Exploratory count contrasts and residual dispersion in paired stromal bands.
Run after run_crc_stromal_organization.py in the release directory.
"""
import json
import run_crc_stromal_organization as base
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = base.OUT_DIR
GROUP = ['resource', 'patient_id']
MARKERS = {'collagen': ['COL1A1','COL1A2','COL3A1'], 'fibroblast': ['FAP','THBS2']}
DIFF = ['diff_dist_overall_eq_rctd','diff_dist_distmatched_eq_rctd',
        'diff_dist_overall_eq_rctd_10seed','diff_dist_overall_q10_rctd']


def rho(x, y):
    if len(x) < 10 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return spearmanr(x, y).statistic


def depth(u, w, n, f):
    ep = w[:, 5]
    use = n | f
    y = np.log2(u[use])
    rec = dict(n_near=n.sum(), n_far=f.sum(),
               median_ratio=np.median(u[n])/np.median(u[f]),
               rho_near=rho(u[n], ep[n]), rho_far=rho(u[f], ep[f]))
    for cut in (10, 15, 20):
        a, b = n & (ep < cut/100), f & (ep < cut/100)
        rec[f'near_below_{cut}'] = a.sum()
        rec[f'far_below_{cut}'] = b.sum()
        rec[f'ratio_below_{cut}'] = np.median(u[a])/np.median(u[b]) if min(a.sum(),b.sum()) >= 10 else np.nan
    for name, cov in [('raw', w[use,:0]), ('epithelial', w[use,5:6]), ('mixture', w[use,:6])]:
        x = np.column_stack((np.ones(len(y)), n[use], cov))
        beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        rec['geomean_ratio_'+name] = 2**beta[1] if rank == x.shape[1] else np.nan
    return rec


# R-HSA-1474228 via MSigDB, retrieved 2026-12-28. CRC pan-CAF from
# Viitala et al. (2026), Fig 5, doi:10.1038/s44320-026-00247-0.
PROGRAMS = {
    'ecm': """A2M ACAN ADAM10 ADAM15 ADAM17 ADAM8 ADAM9 ADAMTS1 ADAMTS16 ADAMTS18
ADAMTS4 ADAMTS5 ADAMTS8 ADAMTS9 BCAN BMP1 BSG CAPN1 CAPN10 CAPN11
CAPN12 CAPN13 CAPN14 CAPN15 CAPN2 CAPN3 CAPN5 CAPN6 CAPN7 CAPN8
CAPN9 CAPNS1 CAPNS2 CASP3 CAST CD44 CDH1 CMA1 COL10A1 COL11A1
COL11A2 COL12A1 COL13A1 COL14A1 COL15A1 COL16A1 COL17A1 COL18A1 COL19A1 COL1A1
COL1A2 COL23A1 COL25A1 COL26A1 COL2A1 COL3A1 COL4A1 COL4A2 COL4A3 COL4A4
COL4A5 COL4A6 COL5A1 COL5A2 COL5A3 COL6A1 COL6A2 COL6A3 COL6A5 COL6A6
COL7A1 COL8A1 COL8A2 COL9A1 COL9A2 COL9A3 CTRB1 CTRB2 CTSB CTSD
CTSG CTSK CTSL CTSS CTSV DCN ELANE ELN FBN1 FBN2
FBN3 FN1 FURIN HSPG2 HTRA1 KLK2 KLK7 KLKB1 LAMA3 LAMA5
LAMB1 LAMB3 LAMC1 LAMC2 MMP1 MMP10 MMP11 MMP12 MMP13 MMP14
MMP15 MMP16 MMP17 MMP19 MMP2 MMP20 MMP24 MMP25 MMP3 MMP7
MMP8 MMP9 NCSTN NID1 OPTC PHYKPL PLG PRSS1 PRSS2 PSEN1
SCUBE1 SCUBE3 SPOCK3 SPP1 TIMP1 TIMP2 TLL1 TLL2 TMPRSS6 TPSAB1""".split(),
    'caf': 'FAP CTHRC1 INHBA THBS2 WNT2 PODNL1 CPXM1'.split(),
}


def median_distance(z):
    if len(z) < 10:
        return np.nan
    z = z.astype(float)
    norm = np.sum(z*z, axis=1)
    dsq = np.maximum(0, norm[:,None]+norm[None,:]-2*(z@z.T))
    return np.median(np.sqrt(dsq[np.triu_indices(len(z),1)]))


def contrasts(counts, genes, u, hvgs, x, r, w, near, far, selected):
    keep = ~np.isin(hvgs, sum(selected.values(), []))
    subset = r[:,keep].astype(float)
    programs = {'retained_genes':keep.sum()}
    for band,mask in [('near',near), ('far',far)]:
        z = subset[mask]
        programs['distance_'+band] = median_distance(z)
        radius = np.linalg.norm(z-z.mean(axis=0),axis=1)
        for key,members in selected.items():
            idx = np.isin(genes,members)
            assert idx.sum()==len(members) and set(genes[idx])==set(members)
            v = np.log1p(counts[mask][:,idx].toarray()/u[mask,None]*1e4).mean(axis=1)
            programs[key+'_iqr_'+band] = np.ptp(np.percentile(v,[25,75]))
            programs[key+'_rho_'+band] = rho(abs(v-np.median(v)),radius)
    for k in ('distance','ecm_iqr','caf_iqr'):
        programs[k+'_delta'] = programs[k+'_far'] - programs[k+'_near']
    restricted = {}
    for cut in (10,15,20):
        lo = w[:,5] < cut/100
        n,f = near & lo, far & lo
        eligible = min(n.sum(),f.sum())>=10
        restricted[f'n_near_{cut}'] = n.sum()
        restricted[f'n_far_{cut}'] = f.sum()
        restricted[f'delta_{cut}'] = median_distance(r[f])-median_distance(r[n]) if eligible else np.nan
        value = np.nan
        if eligible and (n|f).sum()>=30:
            refit = base.residualize_on_rctd(x,n|f,w)
            value = median_distance(refit[f])-median_distance(refit[n])
        restricted[f'refit_{cut}'] = value
    return programs,restricted


def additional_tables(rows, selected):
    outputs = {}
    outputs['members'] = pd.DataFrame([
        dict(program=key, gene_symbol=gene, included=gene in selected[key])
        for key,genes in PROGRAMS.items() for gene in genes])
    summary = []
    for key in ('program','restricted'):
        t = pd.DataFrame(rows[key])
        outputs[key+'_sections'] = t
        group = t.groupby(GROUP)
        cols = [k for k in t if k not in GROUP+['sample_id','retained_genes'] and not k.startswith('n_')]
        p = group[cols].median()
        if key=='restricted':
            for k in cols:
                p['sections_'+k] = group[k].count()
            q3 = pd.read_csv(OUT/'q3_tumor_similarity_sections.tsv',sep='\t').set_index('sample_id')
            for band in ['near','far']:
                assert np.array_equal(t['n_'+band+'_15'],q3.loc[t.sample_id,'n_lowep_eq_'+band])
        else:
            for cohort,g in p.reset_index().groupby('resource'):
                assert len(g)==5
                for program in selected:
                    def corr(df):
                        x,y = df[program+'_iqr_delta'],df.distance_delta
                        return spearmanr(x,y).statistic if x.nunique()>1 and y.nunique()>1 else np.nan
                    loo = [corr(g.drop(i)) for i in g.index]
                    summary.append(dict(resource=cohort,program=program,n=len(g),rho=corr(g),
                                        omit_min=min(loo),omit_max=max(loo)))
        outputs[key+'_patients'] = p.reset_index()
    outputs['associations'] = pd.DataFrame(summary)
    return outputs



def ridge_geometry(y, weights):
    """Return residuals, leverage and I-C for C=(I-H)(I-H)' without a cubic product."""
    design = np.column_stack((np.ones(len(y)), weights[:, :-1]))
    b = np.linalg.solve(design.T @ design + 1e-3 * np.eye(design.shape[1]), design.T)
    hat = design @ b
    return y - design @ (b @ y), hat.diagonal().copy(), hat + hat.T - design @ (b @ b.T) @ design.T


def pair_median(z, reduction=None):
    from scipy.spatial.distance import pdist
    d = pdist(z)
    if reduction is not None:
        i, j = np.triu_indices(len(z), 1)
        v = 1 - (reduction[i,i] + reduction[j,j] - 2*reduction[i,j])/2
        if not (v > 0).all():
            raise ValueError("Nonpositive pair variance")
        d /= np.sqrt(v)
    return np.median(d)


def diagnostics(x, w, near, far, keep, floor):
    # Work in double precision, without changing the primary draw or the marker analysis.
    use = near | far
    y, weights = x[use].astype(float), w[use]
    residual, leverage, reduction = ridge_geometry(y, weights)
    out = {'q25_floor':floor}
    diffs = {}
    perm = np.random.default_rng(816).permutation(y.shape[1])
    first, second = np.split(perm, 2)
    for name, mask in [('near',near[use]), ('far',far[use])]:
        z = residual[mask]
        v = reduction[np.ix_(mask,mask)]
        hv = leverage[mask]
        alt, _, av = ridge_geometry(y[mask], weights[mask])
        # Each pair shares fitted coefficients. Use its own variance, including covariance.
        for key, value in {
            'spot_approx':pair_median(z/np.sqrt(1-hv[:,None])),
            'spot_scaled':pair_median(z/np.sqrt(1-v.diagonal()[:,None])),
            'pair_scaled':pair_median(z,v),
            'separate':pair_median(alt),
            'separate_scaled':pair_median(alt,av)
        }.items():
            diffs[key] = diffs.get(key,0.) + (value if name=='far' else -value)
        ep = weights[mask,base.RCTD_COLS.index('epithelial')]
        dev = np.abs(ep-np.median(ep))
        def radius(a):
            return np.linalg.norm(a-a.mean(axis=0),axis=1)
        rad = radius(z[:,keep])
        # Diagonal of J C_band J, where J centers within the band.
        var = 1-1/len(z)-v.diagonal()+2*v.mean(axis=0)-v.mean()
        if not (var>0).all():
            raise ValueError('Nonpositive centered variance')
        scaled = rad/np.sqrt(var)
        detected = (y[mask]>0).sum(axis=1)
        metrics = dict(leverage=np.median(hv), detected=np.median(detected),
                       level_rho=rho(ep,rad), scaled_level_rho=rho(ep,scaled),
                       scaled_deviation_rho=rho(dev,scaled),
                       detected_rho=rho(detected,radius(z)),
                       half1_rho=rho((y[mask][:,first]>0).sum(1),radius(z[:,second])),
                       half2_rho=rho((y[mask][:,second]>0).sum(1),radius(z[:,first])))
        out.update({k+'_'+name:value for k,value in metrics.items()})
    out.update({'diff_'+k:value for k,value in diffs.items()})
    change = out['detected_near']-out['detected_far']
    out.update(detected_change=change, detected_relative=change/out['detected_far'],
               detected_weighted=change*np.log1p(10000/floor)**2)
    return out


def analyze(sec, ref, panel, weights, rng, expected, selected):
    sid = sec['sample_id']
    counts, spots, ids, genes, qc, _, _ = base.counts_for(sec)
    variants, _, _ = base.geometry_for(sec, spots)
    n, f = variants['exacthex:stroma']
    u = qc['total'].astype(float)
    assert np.median(u[n]) == ref.med_umi_near and np.median(u[f]) == ref.med_umi_far
    w = pd.read_csv(weights/sid/'INFERRED_NORMALIZED_MIXTURE_WEIGHTS.tsv.gz', sep='\t',
                    index_col='barcode').reindex(spots.barcode)[base.RCTD_COLS].to_numpy(float)
    ok = np.isfinite(w).all(axis=1)
    assert np.allclose(w[ok].sum(axis=1),1,atol=1e-5)
    for band, mask in [('near',n),('far',f)]:
        assert np.allclose(w[mask & ok].mean(0),[ref['rctd_'+k+'_'+band] for k in base.RCTD_COLS])
    d = depth(u, w, n & ok, f & ok)
    assert np.array_equal(ids, panel.gene_id.to_numpy(str))
    broad = panel.broad.to_numpy(bool)
    c = counts[:, broad].toarray()
    h = np.argsort(np.var(np.log1p(c/u[:,None]*1e4).astype(np.float32),axis=0))[-2000:]
    x, kn, kf, floor, _ = base.equal_umi_thin_section(c,h,u,n,f,rng)
    assert round(floor,1)==ref.umi_floor and (kn.sum(),kf.sum())==(ref.n_eq_near,ref.n_eq_far)
    # Consume the original no-muscularis draw to preserve the following section's RNG.
    if sec['resource']=='GSE294385':
        nn, ff = variants['exacthex_no_muscularis:stroma']
        if min(nn.sum(),ff.sum()) >= 20:
            base.equal_umi_thin_section(c,h,u,nn,ff,rng)
    r = base.residualize_on_rctd(x, (kn | kf) & ok, w)
    delta = base.fast_overall_corr_dist(r,kf & ok)[1]-base.fast_overall_corr_dist(r,kn & ok)[1]
    print(sid, 'replayed',delta,'source',expected[DIFF[0]],flush=True)
    np.testing.assert_allclose(delta,expected[DIFF[0]],rtol=0,atol=1e-6)
    marker_genes = sum(MARKERS.values(),[])
    keep = ~np.isin(genes[broad][h],marker_genes)
    scores = {'epithelial':w[:,5], 'immune':w[:,4]}
    for name, symbols in MARKERS.items():
        assert all((genes==s).sum()==1 for s in symbols), (sid,symbols)
        scores[name] = np.log1p(counts[:,np.isin(genes,symbols)].toarray()/u[:,None]*1e4).mean(1)
    spread = {k:expected[k] for k in DIFF}
    spread['hvg_retained'] = keep.sum()
    for band, mask in [('near',kn & ok),('far',kf & ok)]:
        z = r[mask][:,keep].astype(float)
        dist = np.linalg.norm(z-z.mean(axis=0),axis=1)
        spread['n_'+band] = len(z)
        for name, score in scores.items():
            v = score[mask]
            spread[f'{name}_iqr_{band}'] = np.ptp(np.percentile(v,[25,75]))
            spread[f'{name}_rho_{band}'] = rho(abs(v-np.median(v)),dist)
    spread.update(diagnostics(x,w,kn & ok,kf & ok,keep,floor))
    return d, spread, *contrasts(counts,genes,u,genes[broad][h],x,r,w,kn & ok,kf & ok,selected)


def main():
    root = base.ROOT
    manifest = root/'config/source_pipeline/source_counts_manifest.json'
    profiles = root/'data/table_inputs/regional_profiles'
    weights = base.RELEASE_INPUTS/'rctd_weights'
    panel = pd.read_csv(profiles/'gene_panels.tsv',sep='\t')
    qc = pd.read_csv(OUT/'s1_sections_qc_rctd.tsv',sep='\t',index_col='sample_id')
    q2 = pd.read_csv(OUT/'q2_section_map_similarity.tsv',sep='\t').groupby('sample_id')[DIFF]
    assert (q2.nunique()==1).all().all()
    rng = np.random.default_rng(20261203)
    common = set.intersection(*(set(df.gene_symbol.drop_duplicates(keep=False)) for _,df in panel.groupby('resource')))
    selected = {k:sorted(common.intersection(v)) for k,v in PROGRAMS.items()}
    print('Program coverage', {k:len(v) for k,v in selected.items()}, flush=True)
    assert len(selected['caf'])==7 and len(selected['ecm'])>0
    rows = {'depth':[], 'spread':[], 'program':[], 'restricted':[]}
    for sec in json.loads(manifest.read_text())['sections']:
        key = {k:sec[k] for k in GROUP+['sample_id']}
        ref = qc.loc[key['sample_id']]
        if not ref.evaluable:
            continue
        assert (ref.resource,ref.patient_id)==(key['resource'],key['patient_id'])
        result = analyze(sec,ref,panel[panel.resource==ref.resource],weights,rng,q2.first().loc[key['sample_id']],selected)
        for name, values in zip(rows,result):
            rows[name].append({**key,**values})
    tables = additional_tables(rows, selected)
    for name in ['depth','spread']:
        items = rows[name]
        t = pd.DataFrame(items)
        assert len(t)==t.sample_id.nunique()==17
        tables[name+'_sections'] = t
        cols = [k for k in t if k.startswith(('rho_', 'median_', 'ratio_', 'geomean_', 'diff_')) or '_rho_' in k or '_iqr_' in k]
        if name=='spread':
            cols = [k for k in t if k not in GROUP+['sample_id','n_near','n_far','hvg_retained']]
        p = t.groupby(GROUP)[cols].median()
        p['sections'] = t.groupby(GROUP).size()
        if name=='depth':
            for cut in (10,15,20):
                p[f'eligible_{cut}'] = t.groupby(GROUP)[f'ratio_below_{cut}'].count()
        else:
            old = pd.read_csv(OUT/'q2_patient_summary.tsv',sep='\t').set_index(GROUP)
            np.testing.assert_allclose(p[DIFF],old.loc[p.index,DIFF],atol=1e-9)
            p['cohort_median_without_patient'] = [p.loc[r,DIFF[0]].drop(i).median() for r,i in p.index]
        assert len(p)==10
        tables[name+'_patients'] = p.reset_index()
    for name, table in tables.items():
        table.to_csv(OUT/f'variation_{name}.tsv',sep='\t',index=False,na_rep='NA')


if __name__ == '__main__':
    main()
