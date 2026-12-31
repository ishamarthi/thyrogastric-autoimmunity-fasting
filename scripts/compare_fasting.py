"""Match every shared disease gene to all eligible Pietzner assays.

Exact symbols are checked against deposited Ensembl identifiers where available.
Stable-ID matches resolve symbol changes. Duplicate assays are retained, never
selected by the smallest P value. Counts of genes with an assay passing are
coverage summaries, not independently calibrated gene-level FDR claims.
"""
from pathlib import Path
import json, re, pandas as pd, numpy as np


R = Path(__file__).resolve().parents[1]
T = R / 'results/tables'

s = pd.read_csv(T / 'shared_genes_with_specificity.csv')
b = pd.read_csv(R / 'results/models/Pietzner2024_overall.csv')
f = pd.read_csv(R / 'results/models/Pietzner2024_timepoints.csv')


# ---------------------------------------------------------------------------
# Gene-to-assay mapping
# ---------------------------------------------------------------------------

# These symbol/UniProt agreements resolve source Ensembl annotation differences.
# References are frozen in data/SOURCES.md.
resolved = {
    'CCL5': ('P13501', 'ENSG00000161570', 'ENSG00000271503'),
    'CCL3': ('P10147', 'ENSG00000006075', 'ENSG00000277632'),
}

mapping = []
coverage = []
for x in s.itertuples():
    ids = set(re.findall(r'ENSG\d+', str(x.HRA_ensembl) + ' ' + str(x.GSE_ensembl_id)))
    for y in b.itertuples():
        targetids = set(re.findall(r'ENSG\d+', str(y.ensembl)))
        symbol = x.gene == y.source_gene
        stable = bool(ids & targetids)
        resolved_conflict = False

        # A symbol match with disagreeing IDs must be one of the listed exceptions.
        if symbol and ids and targetids and not stable:
            assert x.gene in resolved, (x.gene, y.ensembl, ids)
            accession, old, new = resolved[x.gene]
            assert y.uniprot == accession and targetids == {old} and new in ids
            resolved_conflict = True

        if symbol or stable:
            assert len(targetids) <= 1, ('ambiguous complex', y.feature)
            mapping.append(dict(
                gene=x.gene,
                feature=y.feature,
                match_method=(
                    'exact_symbol_uniprot_resolved_ID_difference' if resolved_conflict
                    else 'exact_symbol_and_ensembl' if symbol and stable
                    else 'ensembl' if stable
                    else 'exact_symbol'
                ),
                disease_ensembl=';'.join(sorted(ids)),
            ))

m = pd.DataFrame(mapping)
assert not m.duplicated(['gene', 'feature']).any()
m.to_csv(R / 'results/audits/Pietzner2024_gene_mapping.csv', index=False)


# ---------------------------------------------------------------------------
# Overall results
# ---------------------------------------------------------------------------

overall = s[['gene']].merge(m, on='gene', how='left').merge(b, on='feature', how='left')
overall['availability'] = np.where(overall.feature.notna(), 'reported', 'not_in_reported_protein_table')
overall.to_csv(T / 'fasting_overall_gene_results.csv', index=False)


# ---------------------------------------------------------------------------
# Per-day results
# ---------------------------------------------------------------------------

summary = []
outs = []
for day, part in f.groupby('day', sort=True):
    z = s[['gene']].merge(m, on='gene', how='left').merge(part, on='feature', how='left')
    z['day'] = day
    z['comparison'] = f'day{day}_vs_dayminus2'
    z['status'] = np.select(
        [z.feature.isna(), z.overall_q.lt(.05)],
        ['not_in_reported_protein_table', 'published_overall_significant'],
        default='published_overall_not_significant',
    )
    z['observed_direction'] = np.select(
        [z.feature.isna(), z.effect.lt(0), z.effect.gt(0)],
        ['unavailable', 'lower', 'higher'],
        default='unchanged',
    )
    outs.append(z)

    hit = z[z.feature.notna()]
    selected = hit[hit.overall_q.lt(.05)]
    summary.append(dict(
        day=int(day),
        comparison=z.comparison.iloc[0],
        reported_protein_rows=len(part),
        shared_genes=len(s),
        matched_genes=hit.gene.nunique(),
        matched_assays=len(hit),
        unreported=len(s) - hit.gene.nunique(),
        overall_significant_assays=len(selected),
        overall_significant_genes=selected.gene.nunique(),
        observed_lower_assays=int(selected.effect.lt(0).sum()),
        observed_higher_assays=int(selected.effect.gt(0).sum()),
        lower_genes=sorted(selected.loc[selected.effect.lt(0), 'gene'].unique()),
        higher_genes=sorted(selected.loc[selected.effect.gt(0), 'gene'].unique()),
    ))


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

out = pd.concat(outs, ignore_index=True)
out.to_csv(T / 'fasting_shared_gene_results.csv', index=False)
out[out.feature.notna()].to_csv(T / 'fasting_matched_proteins.csv', index=False)
(R / 'results/fasting_summary.json').write_text(json.dumps(summary, indent=2))

print('Coverage:', len(m), 'assays;', m.gene.nunique(), 'genes')
print('Overall passing matched assays:', int(overall.overall_q.lt(.05).sum()))
for x in summary:
    print(x['day'], 'observed lower/higher:', x['observed_lower_assays'], x['observed_higher_assays'])
