import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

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

    # plotAll: the three figures into out; methods are drawn in registry order so colours and legends stay stable
    @classmethod
    def plotAll(cls, df, methods, scenarios, note, out):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
        methods = [m for m in RankFactory.ids() if m in methods] + [m for m in methods if m not in RankFactory.ids()]
        cls.summary(df, methods, scenarios, note, out)
        cls.paired(df, methods, scenarios, note, out)
        cls.recalls(df, methods, scenarios, note, out)

    # summary: balanced accuracy and wrong labels found vs budget
    @classmethod
    def summary(cls, df, methods, scenarios, note, out):
        fig, axes = cls._panels(scenarios)
        rule = df[df.variant == 'rule']
        for i, sc in enumerate(scenarios):
            for j, (field, label) in enumerate((('balanced_accuracy', 'balanced accuracy'),
                                                ('wrong_labels_found', 'wrong labels found'))):
                ax = axes[i, j]
                for mth in methods:
                    x, mu, se = cls._stat(rule[(rule.scenario == sc) & (rule.method == mth)].groupby('budget'), field)
                    cls._line(ax, x, mu, se, mth)
                cls._styleAxes(ax, sc, 'review budget', label)
                ax.set_xticks(sorted(rule.budget.unique()))

        cls._legend(fig, axes, methods)
        fig.suptitle(f'Review strategies: mean \u00b1 1 SE over seeds.\n{note}', fontsize=10, color=cls.TEXT)
        cls._save(fig, Path(out) / 'strategies_summary.png')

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
        budgets = sorted(b for b in ba.budget.unique() if b > 0)
        fig, axes = cls._panels(scenarios)
        for i, sc in enumerate(scenarios):
            for j, (field, label, skip) in enumerate((('vs_reference', f'BA minus {ref} (same seed)', ref),
                                                      ('vs_quota', "BA minus the rule's own quota control", None))):
                ax = axes[i, j]
                ax.axhline(0, color='#999999', lw=1)
                for mth in methods:
                    d = ba[(ba.scenario == sc) & (ba.method == mth) & (ba.budget > 0)].dropna(subset=[field])
                    if mth == skip or d.empty:
                        continue
                    x, mu, se = cls._stat(d.groupby('budget'), field)
                    cls._line(ax, x, mu, se, mth)
                cls._styleAxes(ax, sc, 'review budget', label)
                ax.set_xticks(budgets)

        cls._legend(fig, axes, methods)
        fig.suptitle(f'Paired differences on the same datasets: mean \u00b1 1 SE.\n{note}', fontsize=10, color=cls.TEXT)
        cls._save(fig, Path(out) / 'strategies_paired.png')

    # recalls: change in each class recall vs budget 0
    @classmethod
    def recalls(cls, df, methods, scenarios, note, out):
        rule = df[df.variant == 'rule']
        base = rule[rule.budget == 0][['seed', 'scenario', 'method', 'recall_0', 'recall_1']]
        d = rule.merge(base, on=['seed', 'scenario', 'method'], suffixes=('', '_0'))
        fig, axes = cls._panels(scenarios, sharey='row')
        for i, sc in enumerate(scenarios):
            for j, c in enumerate((0, 1)):
                ax = axes[i, j]
                ax.axhline(0, color='#999999', lw=1)
                d[f'd{c}'] = d[f'recall_{c}'] - d[f'recall_{c}_0']
                for mth in methods:
                    x, mu, se = cls._stat(d[(d.scenario == sc) & (d.method == mth)].groupby('budget'), f'd{c}')
                    cls._line(ax, x, mu, se, mth)
                cls._styleAxes(ax, sc, 'review budget', f'change in recall of class {c} vs budget 0')
                ax.set_xticks(sorted(d.budget.unique()))
                ax.tick_params(labelleft=True)

        cls._legend(fig, axes, methods)
        fig.suptitle(f'Balance between class recalls: mean \u00b1 1 SE.\n{note}', fontsize=10, color=cls.TEXT)
        cls._save(fig, Path(out) / 'strategies_recalls.png')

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
    def _line(cls, ax, x, mean, se, method):
        color, marker = cls.style(method)
        ax.errorbar(x, mean, yerr=se, color=color, marker=marker, ms=6, lw=2, capsize=2, elinewidth=1,
                    mfc=color, mec=color, label=method)

    @staticmethod
    def _stat(g, col):
        agg = g[col].agg(['mean', 'sem'])
        return agg.index.values, agg['mean'].values, np.nan_to_num(agg['sem'].values)

    # _legend: one legend for the whole figure, right of the panels: the union over panels, in method order
    @staticmethod
    def _legend(fig, axes, methods):
        found = {}
        for ax in axes.ravel():
            for h, l in zip(*ax.get_legend_handles_labels()):
                found.setdefault(l, h)
        labels = [m for m in methods if m in found]
        fig.legend([found[m] for m in labels], labels, loc='center right', fontsize=8, frameon=False)

    @staticmethod
    def _save(fig, path):
        fig.tight_layout(rect=(0, 0, .86, 1))
        fig.subplots_adjust(top=1 - .8 / fig.get_figheight())   # just below the two-line title
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print(path)
