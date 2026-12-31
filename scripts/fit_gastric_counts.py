from pathlib import Path
import os, json
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
import pandas as pd, numpy as np
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from pydeseq2.default_inference import DefaultInference


R = Path(__file__).resolve().parents[1]
W = R / 'data/derived'
O = R / 'results/models'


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
# Differential expression on pseudobulk counts
# ---------------------------------------------------------------------------

summary = {}
for label in ['all', 'strict']:
    out = O / f'gastric_replication_{label}.csv'

    c = pd.read_csv(W / f'pseudobulk_{label}.csv.gz', index_col=0)
    c.columns = c.columns.str.split('.').str[0]
    assert c.columns.is_unique
    c = c.loc[:, c.columns.isin(a.index)]
    keep = (c >= 10).sum(axis=0) >= 5
    c = c.loc[:, keep].astype('int64')

    m = pd.DataFrame(
        {'group': ['AIG' if s.startswith('AIG') else 'HC' for s in c.index]},
        index=c.index,
    )
    summary[label] = {
        'n': len(m),
        'groups': m.group.value_counts().to_dict(),
        'tested_genes': c.shape[1],
    }
    print('Fitting', label, summary[label], flush=True)

    inf = DefaultInference(n_cpus=2)
    dds = DeseqDataSet(counts=c, metadata=m, design='~ group', refit_cooks=True, inference=inf, quiet=True)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=['group', 'AIG', 'HC'], alpha=.05, inference=inf, quiet=True)
    ds.summary()

    f = ds.results_df.copy()
    f.index.name = 'ensembl'
    f['gene'] = f.index.map(a['Gene name'])
    flags = dds.var[[k for k in dds.var if 'converged' in k]]
    f['converged'] = flags.fillna(False).all(axis=1)

    f.to_csv(out)
    pd.DataFrame(dds.layers['normed_counts'], index=c.index, columns=c.columns).to_csv(W / f'normed_{label}.csv.gz')

    summary[label]['converged_genes'] = int(f.converged.sum())
    summary[label]['finite_adjusted_p'] = int(f.padj.notna().sum())
    print('Finished', label, flush=True)

(O / 'gastric_replication_model_summary.json').write_text(json.dumps(summary, indent=2))
