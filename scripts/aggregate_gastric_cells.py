from pathlib import Path
import os, gzip, json, gc
import re

# Thread limits are set before numpy and the other numerical libraries are imported.
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'

import numpy as np, pandas as pd
from scipy.io import mmread
from scipy.stats import median_abs_deviation
from threadpoolctl import threadpool_limits


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

R = Path(__file__).resolve().parents[1]     # repository root
W = R / 'data/derived'                      # pseudobulk outputs
D = R / 'data/source/GSE350856'             # GEO source files
O = R / 'results/audits'                    # audit tables


# ---------------------------------------------------------------------------
# Sample metadata
# ---------------------------------------------------------------------------

# Parse source GEO metadata; retain gene-expression assays, not receptor assays.
soft = gzip.open(D / 'GSE350856_family.soft.gz', 'rt').read()

md = []
for block in soft.split('^SAMPLE = ')[1:]:
    md.append({
        'gsm': block.splitlines()[0],
        'title': re.findall(r'^!Sample_title = (.*)$', block, re.M),
        'files': re.findall(r'^!Sample_supplementary_file.*? = (.*)$', block, re.M),
    })


# ---------------------------------------------------------------------------
# Per-sample quality control and pseudobulk aggregation
# ---------------------------------------------------------------------------

results = {}    # filter label -> donor -> summed counts per gene
aud = []        # one audit record per sample
alls = None     # feature table of the first sample; all samples must match it

for s in md:
    if 'GEX' not in s['title'][0]:
        continue

    donor = s['title'][0].split(', ')[1]
    files = {
        u.split('_')[-1].split('.')[0]: D / u.split('/')[-1]
        for u in s['files']
    }

    # Load features, barcodes and the count matrix (transposed to cells x genes).
    feat = pd.read_csv(
        files['features'],
        sep='\t',
        header=None,
        names=['ensembl', 'symbol', 'type'],
    )
    bars = pd.read_csv(files['barcodes'], sep='\t', header=None)[0]

    with threadpool_limits(limits=2):
        with gzip.open(files['matrix'], 'rb') as f:
            X = mmread(f).T.tocsr()

    assert X.shape == (len(bars), len(feat)) and (X.data >= 0).all()

    if alls is None:
        alls = feat.copy()
        feat.to_csv(O / 'gastric_singlecell_feature_audit.csv', index=False)
    assert feat.equals(alls)

    # Per-cell metrics: total UMIs, detected genes, mitochondrial percentage.
    total = np.asarray(X.sum(axis=1)).ravel()
    ng = X.getnnz(axis=1)
    mt = feat.symbol.str.startswith('MT-').to_numpy()
    pct = np.asarray(X[:, mt].sum(axis=1)).ravel() / np.maximum(total, 1) * 100

    # Upper outlier limits: median + 5 MAD on the log1p scale.
    upper_g = np.expm1(
        np.median(np.log1p(ng)) + 5 * median_abs_deviation(np.log1p(ng))
    )
    upper_n = np.expm1(
        np.median(np.log1p(total)) + 5 * median_abs_deviation(np.log1p(total))
    )

    # Cell filters: the strict set is a subset of the base set.
    base = (ng >= 500) & (pct <= 25) & (ng <= upper_g) & (total <= upper_n)
    strict = base & (ng >= 1000) & (pct <= 15)

    rec = {
        'donor': donor,
        'gsm': s['gsm'],
        'group': 'AIG' if donor.startswith('AIG') else 'HC',
        'input_cells': len(bars),
        'retained_cells': int(base.sum()),
        'strict_cells': int(strict.sum()),
        'upper_genes': upper_g,
        'upper_umis': upper_n,
        'median_genes': float(np.median(ng[base])),
        'median_mito_percent': float(np.median(pct[base])),
    }
    aud.append(rec)

    # Sum counts over the retained cells for each filter.
    for label, mask in [('all', base), ('strict', strict)]:
        results.setdefault(label, {})[donor] = np.asarray(X[mask].sum(axis=0)).ravel()

    print(rec, flush=True)
    del X
    gc.collect()


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

for label, rs in results.items():
    pd.DataFrame(rs, index=alls.ensembl).T.to_csv(W / f'pseudobulk_{label}.csv.gz')

pd.DataFrame(aud).to_csv(O / 'gastric_singlecell_sample_audit.csv', index=False)

print('AGGREGATION COMPLETE', flush=True)
