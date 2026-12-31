"""Extract Pietzner's complete ST2 without changing published model statistics."""
from pathlib import Path
import json, openpyxl


R = Path(__file__).resolve().parents[1]
name = '42255_2024_1008_MOESM2_ESM.xlsx'

w = openpyxl.load_workbook(R / 'data/source/fasting/Pietzner2024' / name, read_only=True, data_only=True)
rows = list(w['ST2'].values)


# ---------------------------------------------------------------------------
# Header checks
# ---------------------------------------------------------------------------

assert rows[3][:9] == (
    'OlinkID', 'Assay', 'Panel', 'UniProt', 'above LOD (%)',
    'ENSEMBL ID', 'HGNC symbol', 'p-value', 'q-value',
)

days = [0, 1, 2, 3, 4, 5, 6, 7, 10]
for j, day in enumerate(days):
    assert rows[2][10 + 3*j] == f'Day {day}'
    assert rows[3][9 + 3*j:12 + 3*j] == ('Effect', 'SE', 'p-value')


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

base = []    # one record per assay
long = []    # one record per assay and day
for i, r in enumerate(rows[4:], 5):
    if not r[0]:
        continue

    d = dict(
        feature=r[0],
        assay=r[1],
        panel=r[2],
        uniprot=r[3],
        percent_above_LOD=r[4],
        ensembl=r[5],
        source_gene=r[6],
        overall_p=r[7],
        overall_q=r[8],
        source_file=name,
        source_sheet='ST2',
        source_row=i,
    )
    base.append(d)

    for j, day in enumerate(days):
        long.append(dict(
            **d,
            day=day,
            comparison=f'day{day}_vs_dayminus2',
            effect=r[9 + 3*j],
            se=r[10 + 3*j],
            pvalue=r[11 + 3*j],
        ))

assert len(base) == 2941

(R / 'data/derived/Pietzner2024_overall.json').write_text(json.dumps(base, indent=2))
(R / 'data/derived/Pietzner2024_timepoints.json').write_text(json.dumps(long, indent=2))
print('Extracted 2941 assays and nine comparisons; original overall q values preserved.')
