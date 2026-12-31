from pathlib import Path
import gzip, io, csv

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Series matrix: sample metadata and expression table
# ---------------------------------------------------------------------------

text = gzip.open(ROOT / 'data/source/GSE233973/bulk_matrix.txt.gz', 'rt').read()
lines = text.splitlines()

# Collect every '!Sample_*' row; a key can occur more than once.
meta = {}
for l in lines:
    if l.startswith('!Sample_'):
        row = next(csv.reader([l], delimiter='\t'))
        meta.setdefault(row[0], []).append(row[1:])

df = pd.read_csv(
    io.StringIO(
        text.split('!series_matrix_table_begin\n')[1]
        .split('!series_matrix_table_end')[0]
    ),
    sep='\t',
    index_col=0,
)


# ---------------------------------------------------------------------------
# Platform annotation
# ---------------------------------------------------------------------------

platform_text = (ROOT / 'data/source/GSE233973/platform.txt').read_text()
platform = pd.read_csv(
    io.StringIO(
        platform_text.split('!platform_table_begin\n')[1]
        .split('!platform_table_end')[0]
    ),
    sep='\t',
    dtype=str,
).set_index('ID')

# Sample columns must match the metadata order, and row IDs must be unique.
assert df.columns.tolist() == meta['!Sample_geo_accession'][0]
assert not df.index.duplicated().any()


# ---------------------------------------------------------------------------
# Sample table
# ---------------------------------------------------------------------------

info = pd.DataFrame({
    'gsm': df.columns,
    'sample': meta['!Sample_title'][0],
    'tissue': meta['!Sample_characteristics_ch1'][0],
    'sex': [x.split(': ')[-1] for x in meta['!Sample_characteristics_ch1'][1]],
})

info['group'] = info.tissue.map({
    'tissue: Gastric mucosa with autoimmune gastritis': 'AIG',
    'tissue: Gastric mucosa with H. pylori-associated gastritis': 'HP',
    'tissue: Normal gastric mucosa': 'Normal',
})
assert info.group.notna().all()


# ---------------------------------------------------------------------------
# Published ages
# ---------------------------------------------------------------------------

# Table 1, https://pmc.ncbi.nlm.nih.gov/articles/PMC10810929/; remove case-ID hyphens only.
clinical = (
    pd.read_csv(ROOT / 'data/source/GSE233973/published_ages.csv')
    .set_index('sample')
    .loc[info['sample']]
    .reset_index()
)

# Sex and group must agree between GEO and the published table.
assert clinical.sex.tolist() == info.sex.tolist() and clinical.group.tolist() == info.group.tolist()
info['age'] = clinical.age.to_numpy()


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

info.to_csv(ROOT / 'results/audits/GSE233973_samples.csv', index=False)
