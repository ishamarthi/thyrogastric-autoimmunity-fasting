from pathlib import Path
import json
import openpyxl


ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'data/derived'
D.mkdir(exist_ok=True, parents=True)

w = openpyxl.load_workbook(
    ROOT / 'data/source/HRA001684/41467_2022_28120_MOESM7_ESM.xlsx',
    read_only=True,
    data_only=True,
)

for name in ['sheet1.bulk-expression-pvalues', 'shee2.sample-characteristics']:
    (D / (name + '.json')).write_text(json.dumps(list(w[name].values), default=str))

# Gene symbols affected by spreadsheet date conversion are not used to map genes:
# analyze_bulk.py maps the stable Ensembl identifier to the shared reference annotation.


w.close()
