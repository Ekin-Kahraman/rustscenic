"""Figures 1 to 4 of the compact manuscript (December 2026), from exact-rerun/data only.

Figure 1  agreement with pySCENIC: fidelity ratio by cell number (TF-bootstrap 95% intervals), by k, and agreement of
          regulons and per-cell activity, between tools against within pySCENIC
Figure 2  same-node time and peak memory, whole workflow and GRN stage, four cell numbers and the full panel
Figure 3  stopping rules: what each rule compares (schematic), and seed-to-seed overlap against relative cost
Figure 4  regulon-level biology: does the perturbed TF's regulon respond, and held-out-donor lineage AUROC
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data'
FIG = HERE.parents[1] / 'figures'
ORANGE, GREY, BASE, LIGHT, BLUE, AXIS = '#d3580d', '#445160', '#808e9e', '#c3ccd5', '#2f6f9f', '#57616C'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'path', 'svg.hashsalt': 'rustscenic',
                     'text.color': '#24292F', 'axes.labelcolor': '#24292F', 'xtick.color': '#24292F',
                     'ytick.color': '#24292F', 'axes.edgecolor': AXIS, 'axes.linewidth': .8, 'grid.color': '#D8DFE5',
                     'grid.linewidth': .8, 'axes.axisbelow': True})
SIZES = [20000, 100000, 500000, 1306127]


def save(fig, name):
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(FIG / f'{name}.{ext}', dpi=300, facecolor='white', bbox_inches='tight',
                    metadata={'Date': None} if ext == 'svg' else ({'CreationDate': None} if ext == 'pdf' else None))
    plt.close(fig)


def label(ax, letter):
    ax.set_title(letter, loc='left', fontweight='bold', fontsize=11, pad=8)


def figure1():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    ax = axes[0]
    rows = [pd.read_csv(DATA / f'fidelity-samenode-{n}.csv').query('k == 50').assign(cells=n) for n in SIZES]
    t = pd.concat(rows)
    ax.errorbar(t.cells / 1000, t.fidelity, yerr=[t.fidelity - t.ci_low, t.ci_high - t.fidelity], color=ORANGE,
                marker='o', ms=5, lw=1.4, capsize=3, label='3,000 genes, 256 TFs')
    fp = pd.read_csv(DATA / 'fidelity-fullpanel-100000.csv').query('k == 50').iloc[0]
    ax.errorbar([100], [fp.fidelity], yerr=[[fp.fidelity - fp.ci_low], [fp.ci_high - fp.fidelity]], color=BLUE,
                marker='D', ms=5, capsize=3, ls='none', label='9,612 genes, 913 TFs')
    ax.axhline(1, color=BASE, lw=.8)
    ax.axhline(.9, color=BASE, lw=.8, ls='--')
    ax.set_xscale('log')
    ax.set_xticks([20, 100, 500, 1306])
    ax.set_xticklabels(['20', '100', '500', '1,306'])
    ax.set_ylim(.85, 1.02)
    ax.set_xlabel('Cells (thousands)')
    ax.set_ylabel('Fidelity ratio (top-50 targets)')
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    label(ax, 'A')
    ax = axes[1]
    for n, style in ((100000, '--'), (1306127, '-')):
        d = pd.read_csv(DATA / f'fidelity-samenode-{n}.csv')
        ax.plot(d.k, d.fidelity, color=ORANGE, ls=style, marker='o', ms=4, label=f'{n:,} cells')
        ax.fill_between(d.k, d.ci_low, d.ci_high, color=ORANGE, alpha=.12, lw=0)
    ax.axhline(1, color=BASE, lw=.8)
    ax.axhline(.9, color=BASE, lw=.8, ls='--')
    ax.set_xscale('log')
    ax.set_xticks([10, 50, 100, 500])
    ax.set_xticklabels(['10', '50', '100', '500'])
    ax.set_ylim(.85, 1.02)
    ax.set_xlabel('Top targets per TF compared (k)')
    ax.set_ylabel('Fidelity ratio')
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    label(ax, 'B')
    ax = axes[2]
    rows = []
    for n in SIZES:
        a = pd.read_csv(DATA / f'regulon-agreement-{n}.csv').set_index('comparison')
        rows.append({'cells': n, 'within': a.loc['within pySCENIC', 'activity_correlation_median'],
                     'between': a.loc['RustScenic vs pySCENIC', 'activity_correlation_median'],
                     'within_t': a.loc['within pySCENIC', 'target_jaccard_shared'],
                     'between_t': a.loc['RustScenic vs pySCENIC', 'target_jaccard_shared']})
    a = pd.DataFrame(rows)
    x = np.arange(len(a))
    ax.bar(x - .2, a.within, .38, color=GREY, label='pySCENIC vs pySCENIC')
    ax.bar(x + .2, a.between, .38, color=ORANGE, label='RustScenic vs pySCENIC')
    ax.plot(x - .2, a.within_t, 'o', color='white', mec=GREY, ms=5)
    ax.plot(x + .2, a.between_t, 'o', color='white', mec=ORANGE, ms=5)
    ax.set_xticks(x)
    ax.set_xticklabels(['20', '100', '500', '1,306'])
    ax.set_ylim(0, 1.32)
    ax.set_yticks([0, .2, .4, .6, .8, 1])
    ax.set_xlabel('Cells (thousands)')
    ax.set_ylabel('Agreement')
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=ORANGE),
                       Line2D([0], [0], marker='o', ls='none', color='white', mec=AXIS)],
              labels=['pySCENIC vs pySCENIC', 'RustScenic vs pySCENIC', 'Target overlap of shared regulons'],
              frameon=False, fontsize=7.5, loc='upper left', ncol=1, borderaxespad=0.2)
    label(ax, 'C')
    save(fig, '04-fidelity-agreement')


def figure2():
    runs = pd.read_csv(DATA / 'samenode-runs.csv')
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), constrained_layout=True)
    specs = [('workflow_min', 'Whole workflow (minutes)', 'A'), ('peak_pss_gb', 'Whole workflow peak memory (GB)', 'B'),
             ('grn_min', 'Network inference (minutes)', 'C'), ('grn_peak_pss_gb', 'Network inference peak memory (GB)', 'D')]
    for ax, (col, ylab, letter) in zip(axes, specs):
        for tool, color, marker in (('rustscenic', ORANGE, 'o'), ('pyscenic', GREY, 's')):
            s = runs[(runs.family == 'samenode') & (runs.tool == tool)]
            med = s.groupby('cells')[col].median()
            ax.plot(med.index / 1000, med.values, color=color, marker=marker, ms=5, lw=1.4)
            ax.scatter(s.cells / 1000, s[col], color=color, s=10, alpha=.6, lw=0)
            f = runs[(runs.family == 'fullpanel') & (runs.tool == tool)]
            ax.scatter(f.cells / 1000 * 1.18, f[col], color=color, marker='D', s=22, facecolors='white', lw=1.2)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xticks([20, 100, 500, 1306])
        ax.set_xticklabels(['20', '100', '500', '1,306'])
        ax.set_xlabel('Cells (thousands)')
        ax.set_ylabel(ylab)
        label(ax, letter)
    fig.legend(handles=[Line2D([0], [0], color=ORANGE, marker='o', label='RustScenic 0.7.0'),
                        Line2D([0], [0], color=GREY, marker='s', label='pySCENIC 0.12.1'),
                        Line2D([0], [0], color=AXIS, marker='D', ls='none', mfc='white', label='Full panel (9,612 genes, 913 TFs)')],
               loc='outside lower center', ncol=3, frameon=False)
    save(fig, '05-same-node')


def figure3():
    b = pd.read_csv(DATA / 'budget-summary.csv')
    fig = plt.figure(figsize=(11, 3.7), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(gs[0])
    ax.axis('off')
    label(ax, 'A')
    boxes = [(0.02, 0.56, 'Original rule (scikit-learn 1.2 and earlier)',
              'Each new tree is judged on the cells it did not see:\nloss before it minus loss after it,\non the same cells. Stop when the\nmean gain over 25 trees turns negative.'),
             (0.02, 0.06, 'Current rule (scikit-learn 1.3 and later)',
              'Each tree is compared with the previous tree,\neach scored on its own random 10% of cells.\nOver 25 trees this reduces to two random\nsamples: training stops by chance.')]
    for x, y, title, text in boxes:
        ax.add_patch(FancyBboxPatch((x, y), .96, .38, boxstyle='round,pad=0.01,rounding_size=0.02',
                                    fc='#f4f6f8' if 'Original' in title else '#fbeee6', ec=AXIS, lw=.8,
                                    transform=ax.transAxes))
        ax.text(x + .03, y + .33, title, transform=ax.transAxes, fontweight='bold', fontsize=8.5, va='top')
        ax.text(x + .03, y + .24, text, transform=ax.transAxes, fontsize=8, va='top', linespacing=1.35)
    for i, (cells, letter) in enumerate(((20000, 'B'), (100000, 'C'))):
        ax = fig.add_subplot(gs[i + 1])
        d = b[b.cells == cells]
        fixed = d[d.setting.str.startswith('trees')].copy()
        fixed['n'] = fixed.setting.str[5:].astype(int)
        fixed = fixed.sort_values('n')
        ax.plot(fixed.cost_vs_current, fixed.top50_seed_overlap, color=BLUE, marker='o', ms=5, lw=1.4, label='Fixed number of trees')
        for _, r in fixed.iterrows():
            ax.annotate(str(r.n), (r.cost_vs_current, r.top50_seed_overlap), textcoords='offset points', xytext=(4, -10), fontsize=7, color=BLUE)
        cur = d[d.setting == 'current'].iloc[0]
        org = d[d.setting == 'original'].iloc[0]
        ax.plot(cur.cost_vs_current, cur.top50_seed_overlap, 's', color=ORANGE, ms=7, label=f'Current rule ({cur.trees_mean:.0f} trees)')
        ax.plot(org.cost_vs_current, org.top50_seed_overlap, 'D', color=GREY, ms=7, label=f'Original rule ({org.trees_mean:.0f} trees)')
        ax.set_xscale('log')
        ax.set_xticks([1, 2, 5, 10, 20, 40])
        ax.set_xticklabels(['1', '2', '5', '10', '20', '40'])
        ax.set_ylim(.35, .85)
        ax.set_xlabel('Network inference time, relative to current rule')
        ax.set_ylabel('Seed-to-seed overlap of top-50 targets')
        ax.set_title(f'{cells:,} cells', fontsize=9)
        ax.legend(frameon=False, fontsize=7.5, loc='lower right')
        label(ax, letter)
    save(fig, '06-stopping-budget')


def figure4():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True, gridspec_kw={'width_ratios': [1, 1, 1.15]})
    colors = {'RustScenic 0.7.0': ORANGE, 'pySCENIC 0.12.1': GREY, 'correlation': BLUE}
    for ax, (name, title, letter) in zip(axes[:2], (('norman-k562', 'TF switched on (CRISPRa, K562)', 'A'),
                                                     ('replogle-k562', 'TF knocked down (CRISPRi, K562)', 'B'))):
        d = pd.read_csv(DATA / f'regulon-response-{name}.csv')
        for i, (method, color) in enumerate(colors.items()):
            s = d[d.method == method]
            ax.scatter(np.full(len(s), i) + np.linspace(-.12, .12, len(s)) * (len(s) > 1), s.auroc, color=color, s=22, zorder=3)
            ax.plot([i - .25, i + .25], [s.auroc.mean()] * 2, color=color, lw=2)
            ax.text(i, .03, f'{s.covered.mean():.0f}/{s.eligible_perturbed_TFs.iloc[0]}', ha='center', fontsize=7, color=AXIS)
        r = d.random_auroc_mean.mean()
        ax.axhline(r, color=BASE, lw=.8, ls='--')
        ax.text(2.45, r + .01, 'random', fontsize=7, color=BASE, ha='right', va='bottom')
        ax.set_xticks(range(3))
        ax.set_xticklabels(['RustScenic', 'pySCENIC', 'Correlation'])
        ax.set_ylim(0, 1)
        ax.set_ylabel("AUROC: perturbed TF's own regulon")
        ax.set_title(title, fontsize=9)
        label(ax, letter)
    ax = axes[2]
    lin = pd.read_csv(DATA / 'lineage-auroc-bmmc.csv')
    lin = lin[lin.tier == 'primary']
    tfs = ['SPI1', 'GATA1', 'EBF1', 'PAX5', 'TCF7']
    x = np.arange(len(tfs))
    for j, (method, color, off) in enumerate((('RustScenic 0.7.0', ORANGE, -.27), ('correlation', BLUE, -.09))):
        s = lin[lin.method == method].set_index('TF').reindex(tfs)
        ax.bar(x + off, s.activity_auroc.fillna(0), .18, color=color, label='RustScenic regulon' if j == 0 else 'Correlation regulon')
        for k, tf in enumerate(tfs):
            if not s.loc[tf, 'regulon_present']:
                ax.text(x[k] + off, .03, 'absent', rotation=90, ha='center', va='bottom', fontsize=6.5, color=AXIS)
    s = lin[lin.method == 'RustScenic 0.7.0'].set_index('TF').reindex(tfs)
    ax.bar(x + .09, s.expression_auroc, .18, color=LIGHT, label="TF's own expression")
    ax.bar(x + .27, s.random_auroc.fillna(lin[lin.method == 'correlation'].set_index('TF').reindex(tfs).random_auroc), .18,
           color='#e6e9ec', label='Random gene sets')
    ax.axhline(.5, color=BASE, lw=.8, ls='--')
    ax.set_xticks(x)
    ax.set_xticklabels(tfs)
    ax.set_ylim(0, 1.32)
    ax.set_yticks([0, .2, .4, .6, .8, 1])
    ax.set_ylabel('Held-out-donor lineage AUROC')
    ax.set_title('BMMC lineage regulators (RNA, 11,724 genes)', fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc='upper center', ncol=2, borderaxespad=0.2)
    label(ax, 'C')
    save(fig, '07-regulon-biology')


if __name__ == '__main__':
    FIG.mkdir(exist_ok=True)
    figure1()
    figure2()
    figure3()
    figure4()
    print('written', sorted(p.name for p in FIG.glob('0[4-7]-*.png')))
