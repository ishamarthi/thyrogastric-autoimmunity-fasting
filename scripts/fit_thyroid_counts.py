"""Exploratory GSE165724 reanalysis. Column mapping is positional, not author-confirmed."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1] / 'data/derived/mpl-cache'))
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from pydeseq2.default_inference import DefaultInference


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/derived'
DATA = ROOT / 'data/source/GSE165724'
OUT = ROOT / 'results/models'
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

print('Loading inputs', flush=True)
raw = pd.read_csv(DATA / 'GSE165724_counts_74Samples.tsv.gz', sep='\t', index_col=0)
assert raw.shape == (63299, 74) and raw.index.is_unique
assert not raw.isna().any().any() and (raw >= 0).all().all()
assert np.equal(raw, raw.astype(np.int64)).all().all()

meta = pd.read_csv(ROOT / 'results/audits/sex_mapping_check.csv').rename(columns={
    'positional_column_hypothesis': 'count_column',
    'gender': 'sex',
    'lymphocytic thyroiditis status': 'original_LT_status',
})
assert list(meta.count_column) == list(raw.columns)


# ---------------------------------------------------------------------------
# Sample metadata
# ---------------------------------------------------------------------------

meta['age'] = pd.to_numeric(meta.age)
meta['age_centered'] = meta.age - meta.age.mean()
meta['condition'] = meta.original_LT_status.map({'LT+': 'LTpos', 'LT-': 'LTneg'})
meta['donor'] = meta.title.str.extract(r'Rep(\d+)').astype(int)
meta['tissue_group'] = meta.title.str.split().str[0]
meta['mapping_status'] = 'Positional GEO order; sex-marker compatible; explicit key unverified'
meta['primary_included'] = meta.tissue_group.eq('NAT')
meta['assigned_counts'] = raw.sum().to_numpy()
meta['genes_detected'] = raw.gt(0).sum().to_numpy()

# Check only gross consistency of the proposed mapping; this does not authenticate donor IDs.
assert meta.loc[meta.sex.eq('M'), 'Y_marker_CPM'].min() > meta.loc[meta.sex.eq('F'), 'Y_marker_CPM'].max()

meta.to_csv(ROOT / 'results/audits/GSE165724_samples.csv', index=False)
meta = meta.set_index('count_column')


# ---------------------------------------------------------------------------
# Primary analysis set
# ---------------------------------------------------------------------------

m = meta.loc[meta.primary_included].copy()
assert len(m) == 46 and m.donor.is_unique and m.condition.value_counts().to_dict() == {'LTneg': 25, 'LTpos': 21}

counts = raw[m.index].T
keep = counts.ge(10).sum(axis=0).ge(21)
counts = counts.loc[:, keep].astype(np.int64)
assert counts.index.equals(m.index)

print(f'Primary analysis: {counts.shape[0]} donors, {counts.shape[1]} retained genes', flush=True)
print(
    m.groupby('condition').agg(
        n=('age', 'size'),
        age_median=('age', 'median'),
        age_min=('age', 'min'),
        age_max=('age', 'max'),
    ),
    flush=True,
)
print(pd.crosstab(m.condition, m.sex), flush=True)


# ---------------------------------------------------------------------------
# Gene annotation
# ---------------------------------------------------------------------------

annotation = pd.read_csv(ROOT / 'data/source/annotation/ensembl_annotation.tsv', sep='\t', dtype=str).rename(columns={
    'Gene stable ID': 'ensembl_id',
    'Gene name': 'gene_symbol',
    'Gene type': 'gene_type',
    'Chromosome/scaffold name': 'chromosome',
})
assert annotation.groupby('ensembl_id').gene_symbol.nunique().max() <= 1
annotation = annotation.drop_duplicates('ensembl_id').set_index('ensembl_id')


# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------

def fit(name, c, md, design):
    result_file = BASE / f'{name}_raw_results.csv'
    print('Fitting', name, design, flush=True)

    inference = DefaultInference(n_cpus=2)
    dds = DeseqDataSet(counts=c, metadata=md, design=design, refit_cooks=True,
        inference=inference, quiet=False)
    matrix = np.asarray(dds.obsm['design_matrix'])
    assert np.linalg.matrix_rank(matrix) == matrix.shape[1]
    dds.deseq2()

    stats = DeseqStats(dds, contrast=['condition', 'LTpos', 'LTneg'], alpha=.05,
        inference=inference, quiet=True)
    stats.summary()
    result = stats.results_df.copy()

    fit_flags = dds.var[[c for c in dds.var if 'converged' in c]].copy()
    fit_flags.to_csv(BASE / f'{name}_convergence.csv')
    result['fit_converged'] = fit_flags.fillna(False).all(axis=1)
    result.to_csv(result_file)
    return result


primary = fit('primary', counts, m, '~ age_centered + sex + condition')


# ---------------------------------------------------------------------------
# Annotated output
# ---------------------------------------------------------------------------

result = primary.copy()
result.index.name = 'ensembl_id_version'
result['ensembl_id'] = result.index.str.split('.').str[0]
result = result.join(annotation, on='ensembl_id')
result['canonical_chromosome'] = result.chromosome.isin([str(i) for i in range(1, 23)] + ['X', 'Y', 'MT'])
result.sort_values('padj', na_position='last').to_csv(OUT / 'thyroid_GSE165724.csv')
