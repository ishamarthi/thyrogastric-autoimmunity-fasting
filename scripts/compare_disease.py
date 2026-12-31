"""Construct only the gene sets reported in this manuscript from full model outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
M = ROOT / 'results/models'
O = ROOT / 'results/tables'
O.mkdir(parents=True, exist_ok=True)

CUT = np.log2(1.5)    # minimum absolute log2 fold change


# ---------------------------------------------------------------------------
# Thyroid: two-cohort comparison
# ---------------------------------------------------------------------------

h = pd.read_csv(M / 'thyroid_HRA001684_reanalysis.csv').set_index('gene')

g = pd.read_csv(M / 'thyroid_GSE165724.csv')
g = (
    g[
        g.gene_type.eq('protein_coding')
        & g.canonical_chromosome
        & g.fit_converged
        & g.gene_symbol.notna()
        & g.pvalue.notna()
    ]
    .sort_values(['baseMean', 'ensembl_id'], ascending=[False, True])
    .drop_duplicates('gene_symbol')
    .set_index('gene_symbol')
)

t = (
    h[['effect', 'q', 'ensembl']]
    .add_prefix('HRA_')
    .join(g[['log2FoldChange', 'padj', 'ensembl_id']].add_prefix('GSE_'), how='inner')
    .dropna(subset=['HRA_q', 'GSE_padj'])
)

# Record, then exclude, genes whose Ensembl identifiers disagree.
t[t.HRA_ensembl != t.GSE_ensembl_id].to_csv(ROOT / 'results/audits/thyroid_identifier_mismatches.csv')
t = t[t.HRA_ensembl == t.GSE_ensembl_id].copy()
t.index.name = 'gene'

t['primary_shared'] = (
    (t.HRA_q < .05)
    & (t.GSE_padj < .05)
    & t.HRA_effect.abs().ge(CUT)
    & t.GSE_log2FoldChange.abs().ge(CUT)
    & (np.sign(t.HRA_effect) == np.sign(t.GSE_log2FoldChange))
)
t.to_csv(O / 'thyroid_two_cohort_all_testable.csv')


# ---------------------------------------------------------------------------
# Thyroid: third-cohort validation
# ---------------------------------------------------------------------------

f = t[t.primary_shared].copy()
f['shared_direction'] = np.where(f.HRA_effect > 0, 'up', 'down')

v = pd.read_csv(M / 'thyroid_GSE29315_validation.csv').set_index('gene')
assert v.index.is_unique

f = f.join(v.add_prefix('GSE29315_'), how='left')
f['available'] = f.GSE29315_effect.notna() & f.GSE29315_q.notna()
f['replicated_primary'] = (
    f.available
    & (f.GSE29315_q < .05)
    & f.GSE29315_effect.abs().ge(CUT)
    & (np.sign(f.GSE29315_effect) == np.sign(f.HRA_effect))
)

f.to_csv(O / 'thyroid_1148_replication_audit.csv')
thyroid = f[f.replicated_primary].copy()
thyroid.to_csv(O / 'thyroid_224_genes.csv')


# ---------------------------------------------------------------------------
# Gastric: two-cohort comparison
# ---------------------------------------------------------------------------

a = pd.read_csv(M / 'gastric_quantile_AIG_vs_Normal.csv').set_index('gene')


def symbols(path):
    return (
        pd.read_csv(path)
        .dropna(subset=['gene'])
        .sort_values(['baseMean', 'ensembl'], ascending=[False, True])
        .drop_duplicates('gene')
        .set_index('gene')
    )


b = symbols(M / 'gastric_replication_all.csv')
assert a.index.is_unique and b.index.is_unique

j = a.add_prefix('GSE233973_').join(b.add_prefix('GSE350856_'), how='outer')
j.index.name = 'gene'

j['testable_both'] = (
    j.GSE233973_q.notna()
    & j.GSE350856_padj.notna()
    & j.GSE350856_converged.fillna(False)
)
j['primary_shared'] = (
    j.testable_both
    & (j.GSE233973_q < .05)
    & (j.GSE350856_padj < .05)
    & j.GSE233973_effect.abs().ge(CUT)
    & j.GSE350856_log2FoldChange.abs().ge(CUT)
    & (np.sign(j.GSE233973_effect) == np.sign(j.GSE350856_log2FoldChange))
)

# Support from the strict cell-filtering analysis.
st = symbols(M / 'gastric_replication_strict.csv')
j = j.join(st[['log2FoldChange', 'padj', 'converged']].add_prefix('strict_'))
j['strict_support'] = (
    j.primary_shared
    & (j.strict_padj < .05)
    & j.strict_log2FoldChange.abs().ge(CUT)
    & (np.sign(j.strict_log2FoldChange) == np.sign(j.GSE233973_effect))
    & j.strict_converged.fillna(False)
)

j['shared_direction'] = np.where(j.GSE233973_effect > 0, 'up', 'down')
j.to_csv(O / 'gastric_all_gene_comparisons.csv')
gastric = j[j.primary_shared].copy()
gastric.to_csv(O / 'gastric_2653_genes.csv')


# ---------------------------------------------------------------------------
# Cross-organ matches
# ---------------------------------------------------------------------------

m = thyroid.join(gastric, how='inner', lsuffix='_thyroid', rsuffix='_gastric')
m['same_direction_across_organs'] = m.shared_direction_thyroid.eq(m.shared_direction_gastric)

for name, source in [('HP_vs_normal', 'HP_vs_Normal'), ('AIG_vs_HP', 'AIG_vs_HP')]:
    d = pd.read_csv(M / f'gastric_quantile_{source}.csv').set_index('gene')
    m = m.join(d.add_prefix(name + '_'))
m.to_csv(O / 'S1_all_162_cross_organ_matches.csv')

s = m[m.same_direction_across_organs].copy()
s['direct_difference'] = (s.AIG_vs_HP_q < .05) & s.AIG_vs_HP_effect.abs().ge(CUT)
s['autoimmune_accentuated'] = s.direct_difference & (np.sign(s.AIG_vs_HP_effect) == np.sign(s.HRA_effect))
s['HP_pass'] = (s.HP_vs_normal_q < .05) & s.HP_vs_normal_effect.abs().ge(CUT)

s.to_csv(O / 'S2_primary_161_gene_set.csv')
s[s.direct_difference].to_csv(O / 'S3_direct_gastritis_differences.csv')


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

summary = {
    'common_thyroid_genes': len(t),
    'two_cohort_thyroid_genes': len(f),
    'third_thyroid_available': int(f.available.sum()),
    'third_thyroid_unavailable': int((~f.available).sum()),
    'thyroid_set': len(thyroid),
    'common_gastric_genes': int(j.testable_both.sum()),
    'gastric_set': len(gastric),
    'gastric_increased': int(gastric.shared_direction.eq('up').sum()),
    'gastric_decreased': int(gastric.shared_direction.eq('down').sum()),
    'gastric_strict_QC_supported': int(gastric.strict_support.sum()),
    'cross_organ_matches': len(m),
    'concordant_increased': int(s.shared_direction_thyroid.eq('up').sum()),
    'discordant': m.index[~m.same_direction_across_organs].tolist(),
    'direct_significant_genes': s.index[s.direct_difference].tolist(),
    'autoimmune_accentuated_count': int(s.autoimmune_accentuated.sum()),
    'shared_also_increased_HP': int((s.HP_pass & (s.HP_vs_normal_effect > 0)).sum()),
}
(ROOT / 'results/disease_summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))


# ---------------------------------------------------------------------------
# Specificity classification
# ---------------------------------------------------------------------------

# Keep absence of a passing infection result separate from a direct difference.
s['HP_test_available'] = s.HP_vs_normal_q.notna() & s.HP_vs_normal_effect.notna()
s['threshold_screen_candidate'] = s.HP_test_available & ~s.HP_pass
s['specificity_status'] = np.select(
    [s.autoimmune_accentuated, s.direct_difference, s.threshold_screen_candidate],
    ['autoimmune_accentuated', 'higher_in_infection', 'HP_threshold_screen_only'],
    default='also_changed_in_infection',
)

s.to_csv(O / 'shared_genes_with_specificity.csv')
s[s.threshold_screen_candidate].to_csv(O / 'threshold_screen_candidates.csv')
s[s.autoimmune_accentuated].to_csv(O / 'autoimmune_accentuated_candidates.csv')

summary['threshold_screen_candidates'] = s.index[s.threshold_screen_candidate].tolist()
summary['HP_results_unavailable'] = int((~s.HP_test_available).sum())
(ROOT / 'results/disease_summary.json').write_text(json.dumps(summary, indent=2))
