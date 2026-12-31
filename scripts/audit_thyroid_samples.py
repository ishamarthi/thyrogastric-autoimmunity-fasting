from pathlib import Path
import gzip, re, json, zipfile, xml.etree.ElementTree as ET

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/source/GSE165724'
OUT = ROOT / 'results/audits'
OUT.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# GEO sample metadata
# ---------------------------------------------------------------------------

soft = gzip.open(DATA / 'GSE165724_family.soft.gz', 'rt').read()

rows = []
for block in soft.split('^SAMPLE = ')[1:]:
    gsm = block.splitlines()[0]

    def field(key):
        return re.search(r'^!Sample_' + key + r' = (.*)$', block, re.M).group(1)

    characteristics = dict(
        s.split(': ', 1)
        for s in re.findall(r'^!Sample_characteristics_ch1 = (.*)$', block, re.M)
    )
    rows.append(dict(
        gsm=gsm,
        title=field('title'),
        library=field('description'),
        **characteristics,
    ))

# Count columns are assumed to follow GEO sample order (a hypothesis).
meta = pd.DataFrame(rows)
meta.insert(0, 'positional_column_hypothesis', [f'Sample {i+1}' for i in range(len(meta))])
meta.to_csv(OUT / 'geo_metadata_positional_hypothesis.csv', index=False)

print(meta.to_string(index=False))
print('\nSample design:')
print(pd.crosstab(meta['tissue type'], meta['lymphocytic thyroiditis status']))


# ---------------------------------------------------------------------------
# Sex-marker check of the column mapping
# ---------------------------------------------------------------------------

counts = pd.read_csv(DATA / 'GSE165724_counts_74Samples.tsv.gz', sep='\t', index_col=0)
counts.index = counts.index.str.split('.').str[0]
annotation = pd.read_csv(ROOT / 'data/source/annotation/ensembl_annotation.tsv', sep='\t')

cpm = counts.div(counts.sum(), axis=1) * 1e6
assert list(counts.columns) == list(meta.positional_column_hypothesis)

for name, symbols in [
    ('Y_marker_CPM', ['RPS4Y1', 'DDX3Y', 'KDM5D', 'UTY']),
    ('XIST_CPM', ['XIST']),
]:
    ids = annotation.loc[annotation['Gene name'].isin(symbols), 'Gene stable ID']
    meta[name] = cpm.loc[cpm.index.intersection(ids)].sum().to_numpy()

meta.to_csv(OUT / 'sex_mapping_check.csv', index=False)
