"""Show day-7 effects for all matched assays passing the published overall test."""
from pathlib import Path
import os
R = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(R / 'data/derived/mpl-cache'))
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

f = pd.read_csv(R / 'results/tables/fasting_matched_proteins.csv')
z = f[f.day.eq(7) & f.overall_q.lt(.05)].sort_values(['effect', 'feature']).copy()
z['label'] = z.apply(lambda x: x.gene + (' / ' + x.feature if x.gene == 'IDO1' else ''), axis=1)
z['bar_color'] = z.effect.map(lambda x: '#27834B' if x < 0 else '#C8453D')
z.to_csv(R / 'results/tables/fasting_day7_chart_data.csv', index=False)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

fig, ax = plt.subplots(figsize=(8, 9.0))
ax.barh(z.label, z.effect, color=z.bar_color, height=.68)
ax.invert_yaxis()
ax.axvline(0, color='#444444', lw=.8)
ax.set_xlim(min(-2.65, z.effect.min() - .35), max(1.65, z.effect.max() + .35))
ax.set_xlabel('Change from prefasting baseline\n(baseline standard-deviation units)', labelpad=9)
ax.set_title('Observed plasma-protein changes at day 7', fontsize=12, weight='bold', pad=36)
ax.legend(
    handles=[Patch(facecolor='#27834B', label='Decrease'), Patch(facecolor='#C8453D', label='Increase')],
    loc='lower center',
    bbox_to_anchor=(.5, 1.005),
    ncol=2,
    frameon=False,
)
ax.xaxis.grid(True, color='#e6e6e6')
ax.set_axisbelow(True)
ax.tick_params(axis='y', length=0)

# Value labels beside each bar.
for i, x in enumerate(z.itertuples()):
    ax.text(
        x.effect + (-.05 if x.effect < 0 else .05),
        i,
        f'{x.effect:+.2f}',
        va='center',
        ha='right' if x.effect < 0 else 'left',
        fontsize=8,
    )

fig.subplots_adjust(left=.27, right=.97, top=.88, bottom=.1)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

D = R / 'manuscript/figures'
D.mkdir(exist_ok=True)
fig.savefig(D / 'day7_protein_changes.png', dpi=240, facecolor='white')
fig.savefig(D / 'day7_protein_changes.svg', facecolor='white')
plt.close(fig)

print(f'Rendered {len(z)} assays selected by the published overall test; day-7 effects are descriptive.')
