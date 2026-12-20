import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ..RankFactory import RankFactory


# PlottingTools: Tools for plotting the graphs
class PlottingTools:
    PALETTE = [('#8c8c8c', 'o'), ('#6a4ce2', 'X'), ('#257de0', 'o'), ('#ec4647', '*'), ('#00b894', '^'),
               ('#f2a600', 'D'), ('#ee7fac', 'v'), ('#008a17', 'P'), ('#f47230', 's')]
    EXTRA_MARKERS = 'hp<>d8H'
    TEXT, GRID = '#333333', '#e6e6e6'

    @classmethod
    def style(cls, method):
        order = RankFactory.comparableIds() + [i for i in RankFactory.ids() if i not in RankFactory.comparableIds()]
        k = order.index(method) if method in order else len(order)
        if k < len(cls.PALETTE):
            return cls.PALETTE[k]

        return '#555555', cls.EXTRA_MARKERS[(k - len(cls.PALETTE)) % len(cls.EXTRA_MARKERS)]

    # loadRunner: results of the supplied runner
    @staticmethod
    def loadRunner(folders):
        frames = []
        for k, folder in enumerate(map(Path, folders)):
            m = pd.read_csv(folder / 'metrics.csv')
            sid = json.loads((folder / 'run.json').read_text()).get('rank_strategy_id', 'student')
            m['variant'] = np.where(m.method.str.endswith('_quota_control'), 'quota', 'rule')
            m['method'] = m.method.str.replace('_quota_control', '', regex=False).replace({'student': sid})
            if k > 0:
                m = m[m.method == sid]
            frames.append(m)

        df = pd.concat(frames, ignore_index=True)
        # A strategy that is also a runner baseline appears twice with identical rows: keep one.
        df = df.drop_duplicates(subset=['seed', 'scenario', 'method', 'variant', 'budget'], keep='last')
        split = json.loads((Path(folders[0]) / 'run.json').read_text()).get('split', '?')
        return df, f'runner, {split} split, {df.seed.nunique()} seeds'

    # plotAll: the five figures into out; methods are drawn in registry order so colours and legends stay stable
    @classmethod
    def plotAll(cls, df, methods, scenarios, note, out):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
        methods = [m for m in RankFactory.ids() if m in methods] + [m for m in methods if m not in RankFactory.ids()]
        methods = [m for m in methods if m in set(df.method)]
        cls.balancedAccuracy(df, methods, scenarios, note, out)
        cls.recalls(df, methods, scenarios, note, out)
        cls.wrongLabels(df, methods, scenarios, note, out)
        cls.paired(df, methods, scenarios, note, out)
        cls.runtime(df, methods, scenarios, note, out)

    # balancedAccuracy: BA vs budget and BA gained over budget 0 (same seed), each rule (solid)
    # beside its matched quota control (dashed)
    @classmethod
    def balancedAccuracy(cls, df, methods, scenarios, note, out):
        zero = df[(df.variant == 'rule') & (df.budget == 0)][['seed', 'scenario', 'method', 'balanced_accuracy']]
        d = df.merge(zero, on=['seed', 'scenario', 'method'], suffixes=('', '_0'))
        d['gain'] = d['balanced_accuracy'] - d['balanced_accuracy_0']
        fig, axes = cls._panels(scenarios)
        for i, sc in enumerate(scenarios):
            for j, (field, label) in enumerate((('balanced_accuracy', 'balanced accuracy'),
                                                ('gain', 'BA gained over budget 0 (same seed)'))):
                ax = axes[i, j]
                if field == 'gain':
                    ax.axhline(0, color='#999999', lw=1)
                cls._curves(ax, d[d.scenario == sc], methods, field, quota=True)
                cls._styleAxes(ax, sc, 'review budget', label)

        fig.legend(handles=cls._handles(methods, quota=True), loc='center right', fontsize=8, frameon=False)
        fig.suptitle(f'Figure 1. Balanced accuracy vs budget, rule beside its matched quota control: mean \u00b1 1 SE.'
                     f'\n{note}', fontsize=10, color=cls.TEXT)
        cls._save(fig, Path(out) / 'fig1_balanced_accuracy.png')

    # recalls: recall of each class vs budget
    @classmethod
    def recalls(cls, df, methods, scenarios, note, out):
        fig, axes = cls._panels(scenarios, sharey='row')
        for i, sc in enumerate(scenarios):
            for j, c in enumerate((0, 1)):
                ax = axes[i, j]
                cls._curves(ax, df[df.scenario == sc], methods, f'recall_{c}')
                cls._styleAxes(ax, sc, 'review budget', f'recall of class {c}' + (' (minority)' if c == 1 else ''))
                ax.tick_params(labelleft=True)

        fig.legend(handles=cls._handles(methods), loc='center right', fontsize=8, frameon=False)
        fig.suptitle(f'Figure 2. Class recalls vs budget: mean \u00b1 1 SE.\n{note}', fontsize=10, color=cls.TEXT)
        cls._save(fig, Path(out) / 'fig2_class_recalls.png')

    # wrongLabels: wrong labels found (and so corrected) vs budget
    @classmethod
    def wrongLabels(cls, df, methods, scenarios, note, out):
        fig, axes = cls._row(scenarios)
        for ax, sc in zip(axes, scenarios):
            cls._curves(ax, df[df.scenario == sc], methods, 'wrong_labels_found')
            cls._styleAxes(ax, sc, 'review budget', 'wrong labels found')

        fig.legend(handles=cls._handles(methods), loc='center right', fontsize=8, frameon=False)
        fig.suptitle(f'Figure 3. Wrong labels found vs budget: mean \u00b1 1 SE.\n{note}', fontsize=10, color=cls.TEXT)
        cls._save(fig, Path(out) / 'fig3_wrong_labels.png')

    # paired: BA difference vs the reference strategy (same seed) and vs each rule's own quota control
    @classmethod
    def paired(cls, df, methods, scenarios, note, out, ref=None):
        ref = ref or RankFactory.reference()
        key = ['seed', 'scenario', 'budget']
        ba = df.pivot_table(index=key + ['method'], columns='variant', values='balanced_accuracy').reset_index()
        refRows = ba[ba.method == ref][key + ['rule']].rename(columns={'rule': 'ref'})
        ba = ba.merge(refRows, on=key)
        ba['vs_reference'] = ba['rule'] - ba['ref']
        ba['vs_quota'] = ba['rule'] - ba['quota'] if 'quota' in ba else np.nan
        ba = ba[ba.budget > 0]
        fig, axes = cls._panels(scenarios)
        for i, sc in enumerate(scenarios):
            for j, (field, label, skip) in enumerate((('vs_reference', f'BA minus {ref} (same seed)', ref),
                                                      ('vs_quota', "BA minus the rule's own quota control", None))):
                ax = axes[i, j]
                ax.axhline(0, color='#999999', lw=1)
                cls._curves(ax, ba[ba.scenario == sc].dropna(subset=[field]), [m for m in methods if m != skip], field)
                cls._styleAxes(ax, sc, 'review budget', label)

        fig.legend(handles=cls._handles(methods), loc='center right', fontsize=8, frameon=False)
        fig.suptitle(f'Figure 4. Paired BA differences on the same datasets vs budget: mean \u00b1 1 SE.\n{note}',
                     fontsize=10, color=cls.TEXT)
        cls._save(fig, Path(out) / 'fig4_paired_ba.png')

    # runtime: selection seconds per draw (OOF fit + rank()) for each strategy
    @classmethod
    def runtime(cls, df, methods, scenarios, note, out):
        fig, axes = cls._row(scenarios)
        for ax, sc in zip(axes, scenarios):
            cls._runtime(ax, df[df.scenario == sc], methods, sc)
        fig.suptitle(f'Figure 5. Selection runtime per draw (OOF fit + rank()): mean \u00b1 1 SE.\n{note}',
                     fontsize=10, color=cls.TEXT)
        fig.tight_layout()
        fig.subplots_adjust(top=1 - .8 / fig.get_figheight())
        fig.savefig(Path(out) / 'fig5_runtime.png', dpi=160)
        plt.close(fig)
        print(Path(out) / 'fig5_runtime.png')

    # _curves: one line per method of field vs budget (rule rows); with quota, each quota control dashed beside it
    @classmethod
    def _curves(cls, ax, d, methods, field, quota=False):
        variants = ('rule', 'quota') if quota else ('rule',)
        for mth in methods:
            for variant in variants:
                g = d[(d.method == mth) & (d.variant == variant)] if 'variant' in d else d[d.method == mth]
                if g.empty:
                    continue
                x, mu, se = cls._stat(g.groupby('budget'), field)
                cls._line(ax, x, mu, se, mth, dashed=variant == 'quota')
        ax.set_xticks(sorted(d.budget.unique()))

    # _handles: legend entries, one per method, led by the line-style key when quota controls are drawn
    @classmethod
    def _handles(cls, methods, quota=False):
        keys = [Line2D([], [], color=cls.TEXT, lw=2, marker='o', ms=5, label='rule'),
                Line2D([], [], color=cls.TEXT, lw=1.5, ls='--', marker='o', ms=5, mfc='white',
                       label='matched quota control')] if quota else []

        return keys + [Line2D([], [], color=cls.style(m)[0], marker=cls.style(m)[1], lw=2, ms=6, label=m) for m in methods]

    # _row: one row of panels, one per scenario
    @staticmethod
    def _row(scenarios):
        fig, axes = plt.subplots(1, len(scenarios), figsize=(12.5, 4.6), squeeze=False)

        return fig, axes[0]

    # _runtime: mean selection seconds per strategy (one value per draw), log scale
    @classmethod
    def _runtime(cls, ax, d, methods, sc):
        cls._styleAxes(ax, sc, 'seconds per draw (log scale)', '')
        if 'selection_seconds' not in d or d.selection_seconds.isna().all():
            ax.text(.5, .5, 'runtime not recorded\nin these results', ha='center', va='center',
                    transform=ax.transAxes, color=cls.TEXT)
            ax.set_xticks([]); ax.set_yticks([])
            return
        per = d[(d.variant == 'rule') & (d.budget == 0)].groupby('method').selection_seconds
        shown = [m for m in methods if m in per.groups and per.get_group(m).max() > 0]
        mu = np.array([per.get_group(m).mean() for m in shown])
        se = np.nan_to_num([per.get_group(m).sem() for m in shown])
        y = np.arange(len(shown))[::-1]
        ax.barh(y, mu, xerr=se, color=[cls.style(m)[0] for m in shown], height=.6,
                error_kw={'elinewidth': 1, 'capsize': 2, 'ecolor': '#555555'})
        ax.set_xscale('log')
        ax.set_yticks(y)
        ax.set_yticklabels(shown, fontsize=7)
        for yy, v, e in zip(y, mu, se):          # label just past the error bar
            ax.text((v + e) * 1.12, yy, f'{v:.2g}s', va='center', fontsize=7, color=cls.TEXT)
        ax.set_xlim(mu.min() / 2, (mu + se).max() * 6)
        ax.grid(axis='y', visible=False)

    @staticmethod
    def _panels(scenarios, **kw):
        return plt.subplots(len(scenarios), 2, figsize=(12.5, 3.6 * len(scenarios) + .4), squeeze=False, **kw)

    @classmethod
    def _styleAxes(cls, ax, title, xlabel, ylabel):
        ax.set_title(title, color=cls.TEXT, loc='left', fontsize=10)
        ax.set_xlabel(xlabel, color=cls.TEXT)
        ax.set_ylabel(ylabel, color=cls.TEXT)
        ax.grid(color=cls.GRID, lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=cls.TEXT, labelsize=8)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color('#bbbbbb')

    @classmethod
    def _line(cls, ax, x, mean, se, method, dashed=False):
        color, marker = cls.style(method)
        if dashed:          # a matched quota control: same colour, dashed line, hollow marker, no legend entry
            ax.errorbar(x, mean, yerr=se, color=color, marker=marker, ms=5, lw=1.5, ls='--', capsize=2, elinewidth=1,
                        mfc='white', mec=color, alpha=.85)
            return

        ax.errorbar(x, mean, yerr=se, color=color, marker=marker, ms=6, lw=2, capsize=2, elinewidth=1,
                    mfc=color, mec=color, label=method)

    @staticmethod
    def _stat(g, col):
        agg = g[col].agg(['mean', 'sem'])
        return agg.index.values, agg['mean'].values, np.nan_to_num(agg['sem'].values)

    @staticmethod
    def _save(fig, path):
        fig.tight_layout(rect=(0, 0, .86, 1))
        fig.subplots_adjust(top=1 - .8 / fig.get_figheight())   # just below the two-line title
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print(path)
