from pathlib import Path
import os, json, gzip, io
os.environ['OPENBLAS_NUM_THREADS'] = '2'
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


R = Path(__file__).resolve().parents[1]
W = R / 'data/derived'
D = W
O = R / 'results/models'
O.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def bh(p):
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    m = np.isfinite(p)
    q[m] = multipletests(p[m], method='fdr_bh')[1]
    return q


def fit(y, x, c):
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    c = np.asarray(c, float)
    assert np.linalg.matrix_rank(x) == x.shape[1] and np.isfinite(y).all()

    # Least squares with leverage-adjusted (heteroskedasticity-robust) standard errors.
    proj = np.linalg.solve(x.T @ x, x.T)
    b = proj @ y
    res = y - x @ b
    hat = np.einsum('ij,ji->i', x, proj)
    se = np.sqrt((c @ proj)**2 @ ((res / (1 - hat[:, None]))**2))
    effect = c @ b
    t = effect / se
    p = 2 * stats.t.sf(abs(t), len(x) - x.shape[1])
    m = stats.t.ppf(.975, len(x) - x.shape[1]) * se

    return pd.DataFrame({
        'effect': effect,
        'se': se,
        'p': p,
        'q': bh(p),
        'low': effect - m,
        'high': effect + m,
    })


# ---------------------------------------------------------------------------
# Gene annotation
# ---------------------------------------------------------------------------

a = pd.read_csv(R / 'data/source/annotation/ensembl_annotation.tsv', sep='\t', dtype=str)
a = (
    a[
        a['Gene type'].eq('protein_coding')
        & a['Chromosome/scaffold name'].isin([str(i) for i in range(1, 23)] + ['X', 'Y', 'MT'])
    ]
    .drop_duplicates('Gene stable ID')
    .set_index('Gene stable ID')
)


# ---------------------------------------------------------------------------
# Thyroid bulk RNA-seq (HRA001684)
# ---------------------------------------------------------------------------

rows = json.load(open(D / 'sheet1.bulk-expression-pvalues.json'))
raw = pd.DataFrame(rows[4:], columns=rows[3])
raw = raw[raw.ENSEMBL.isin(a.index)].copy()

rows = json.load(open(D / 'shee2.sample-characteristics.json'))
meta = (
    pd.DataFrame(rows[4:], columns=['sample', 'group', 'lane', 'sex', 'age', 'batch'])
    .dropna(subset=['sample'])
    .set_index('sample')
)
meta.age = pd.to_numeric(meta.age)
meta.batch = meta.batch.astype(str)
assert len(meta) == 66 and meta.index.is_unique

samples = list(raw.columns[6:])
assert set(samples) == set(meta.index)
meta = meta.loc[samples]

# Keep the highest-expressed Ensembl entry for each gene symbol.
raw['gene'] = raw.ENSEMBL.map(a['Gene name'])
raw = raw.dropna(subset=['gene'])
raw['mean'] = raw[samples].mean(axis=1)
raw = (
    raw.sort_values(['mean', 'ENSEMBL'], ascending=[False, True])
    .drop_duplicates('gene')
    .set_index('gene')
)

y = np.log2(raw[samples].to_numpy(float).T + 1)
x = np.column_stack([
    np.ones(66),
    meta.group.eq('HT'),
    meta.sex.str.lower().eq('male'),
    meta.age - meta.age.mean(),
    pd.get_dummies(meta.batch, drop_first=True),
]).astype(float)
c = np.zeros(x.shape[1])
c[1] = 1

f = fit(y, x, c)
f.index = raw.index
f.index.name = 'gene'
f['ensembl'] = raw.ENSEMBL
f['published_effect'] = pd.to_numeric(raw.log2FoldChange)
f['published_q'] = pd.to_numeric(raw.qval)
f['published_p'] = pd.to_numeric(raw.pval)

f.to_csv(O / 'thyroid_HRA001684_reanalysis.csv')
meta.to_csv(R / 'results/audits/HRA001684_samples.csv')
pd.DataFrame(y, index=meta.index, columns=raw.index).to_csv(W / 'thyroid_log_expression.csv.gz')


# ---------------------------------------------------------------------------
# Thyroid validation cohort (GSE29315)
# ---------------------------------------------------------------------------

# Independent thyroid microarray cohort
text = gzip.open(R / 'data/source/GSE29315/GSE29315_series_matrix.txt.gz', 'rt').read()
rr = pd.read_csv(
    io.StringIO(
        text.split('!series_matrix_table_begin\n')[1]
        .split('!series_matrix_table_end')[0]
    ),
    sep='\t',
    index_col=0,
)


def vals(prefix):
    return next(l for l in text.splitlines() if l.startswith(prefix + '\t')).split('\t')[1:]


mt = pd.DataFrame({
    'gsm': [s.strip('"') for s in vals('!Sample_geo_accession')],
    'title': [s.strip('"') for s in vals('!Sample_title')],
    'diagnosis': [s.strip('"').split(': ', 1)[-1] for s in vals('!Sample_characteristics_ch1')],
}).set_index('gsm')
mt = mt[mt.diagnosis.isin(['hashimoto thyroiditis', 'hyperplasia'])]
assert len(mt) == 14

ann = (
    pd.read_csv(R / 'data/source/GSE29315/GSE29315_platform.tsv', sep='\t', dtype=str)
    .set_index('ID')
    .reindex(rr.index)
)
keep = ann['Gene Symbol'].isin(set(a['Gene name'].dropna()))
rr = rr.loc[keep, mt.index]
rr.index = ann.loc[keep, 'Gene Symbol']
rr = rr.groupby(level=0).median()
rr = rr[rr.std(axis=1) > 0]

v = fit(rr.T, np.column_stack([np.ones(14), mt.diagnosis.eq('hashimoto thyroiditis')]), [0, 1])
v.index = rr.index
v.index.name = 'gene'
v.to_csv(O / 'thyroid_GSE29315_validation.csv')
mt.to_csv(R / 'results/audits/GSE29315_samples.csv')


# ---------------------------------------------------------------------------
# Gastric microarray (GSE233973)
# ---------------------------------------------------------------------------

# Fit gastric contrasts directly from the deposited microarray and clinical metadata.
gt = gzip.open(R / 'data/source/GSE233973/bulk_matrix.txt.gz', 'rt').read()
gr = pd.read_csv(
    io.StringIO(
        gt.split('!series_matrix_table_begin\n')[1]
        .split('!series_matrix_table_end')[0]
    ),
    sep='\t',
    index_col=0,
)

gt = (R / 'data/source/GSE233973/platform.txt').read_text()
ga = (
    pd.read_csv(
        io.StringIO(gt.split('!platform_table_begin\n')[1].split('!platform_table_end')[0]),
        sep='\t',
        dtype=str,
    )
    .set_index('ID')
    .reindex(gr.index)
)

keep = ga.CONTROL_TYPE.str.upper().eq('FALSE') & np.isfinite(gr.to_numpy()).all(axis=1)
gr = gr.loc[keep]
ga = ga.loc[keep]

# Log2 transform, then quantile normalization.
log = np.log2(np.maximum(gr.to_numpy(float), 1))
target = np.sort(log, axis=0).mean(axis=1)
qn = np.column_stack([
    np.interp(
        stats.rankdata(log[:, j], method='average') - 1,
        np.arange(len(target)),
        target,
    )
    for j in range(log.shape[1])
])

gm = pd.read_csv(R / 'results/audits/GSE233973_samples.csv').set_index('gsm').loc[gr.columns]
xg = np.column_stack([
    np.ones(len(gm)),
    gm.group.eq('AIG'),
    gm.group.eq('HP'),
    gm.sex.eq('Male'),
    gm.age - gm.age.mean(),
]).astype(float)

cg = {
    'AIG_vs_Normal': [0, 1, 0, 0, 0],
    'HP_vs_Normal': [0, 0, 1, 0, 0],
    'AIG_vs_HP': [0, 1, -1, 0, 0],
}

keep = ga.GENE_SYMBOL.isin(set(a['Gene name'].dropna()))

for label, values in [('quantile', qn)]:
    gy = (
        pd.DataFrame(values[keep.to_numpy()], index=ga.loc[keep, 'GENE_SYMBOL'], columns=gr.columns)
        .groupby(level=0)
        .median()
    )
    gy = gy[gy.std(axis=1) > 0]

    for name, c in cg.items():
        gf = fit(gy.T, xg, c)
        gf.index = gy.index
        gf.index.name = 'gene'
        gf.to_csv(O / f'gastric_{label}_{name}.csv')
