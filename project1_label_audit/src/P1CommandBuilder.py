import argparse
import ast
import os
from pathlib import Path

from .CommandBuilder import BaseCommandBuilder
from .DataFactory import DataFactory
from .DataLoader import SCENARIOS
from .RankFactory import RankFactory

# Run options for data that runs through our comparison engine (not the supplied runner): their defaults.
RUN_DEFAULTS = dict(scenarios=list(SCENARIOS), budgets=[25, 50, 100], draws=30, start_seed=10000,
                    workers=max(1, min(6, (os.cpu_count() or 2) - 1)))


# P1CommandBuilder: CLI for Project 1
class P1CommandBuilder(BaseCommandBuilder):
    def __init__(self, root: Path):
        self._root = Path(root)
        super().__init__('Run Project 1 (label auditing) with chosen review-ranking strategies on chosen data,\n'
                         'and plot the results.\n'
                         'Data with the supplied runner: the supplied baselines run alongside each strategy (its rows\n'
                         'are labelled "student"). Other data: every method gets its quota control and the reference\n'
                         f'strategy ({RankFactory.reference()}) always runs.')

    def _addArguments(self):
        p = self._argParser
        p.add_argument('-d', '--data', type=str, choices=DataFactory.ids(), default=DataFactory.DEFAULT_ID,
                       metavar='ID', help='id of the registered dataset (default: %(default)s):\n'
                                          '  id               [source] description  (settings)\n' + DataFactory.describe())
        p.add_argument('-r', '--rankAlgo', type=str, nargs='+', choices=RankFactory.ids(), metavar='ID',
                       help=f'one or more registered strategy ids (default: "{RankFactory.DEFAULT_ID}" with the supplied\n'
                            'runner, every strategy but the placeholder otherwise):\n'
                            '  id               [algorithm] description  default params\n' + RankFactory.describe())
        p.add_argument('-p', '--param', type=str, action='append', default=[],
                       help='strategy parameter as KEY=VALUE, repeatable, applied to every chosen strategy (e.g. -p alpha=2)')
        p.add_argument('--plot', action=argparse.BooleanOptionalAction, default=True,
                       help='draw the five figures: BA (+ gain), class recalls, wrong labels found, paired BA, runtime')
        p.add_argument('-o', '--output', type=Path,
                       help='output folder (default: results/project1_<split>_<id> with the supplied runner,\n'
                            'results/project1_runs/<data settings>_<run hash> otherwise)')
        p.add_argument('-l', '--list', action='store_true', help='list the datasets and strategies and exit')

        g = p.add_argument_group('data settings (each applies only to the datasets listed with it)')
        for spec in DataFactory.paramSpecs().values():
            accepted = DataFactory.accepting(spec.name)
            defaults = list(dict.fromkeys(str(DataFactory.entry(i).defaults[spec.name] or 'all') for i in accepted))
            g.add_argument(spec.flag, dest=spec.name, type=spec.type, choices=spec.choices, default=None,
                           help=f'{spec.help} (default {" / ".join(defaults)}) [{", ".join(accepted)}]')

        r = p.add_argument_group('run options (data not evaluated by the supplied runner)')
        r.add_argument('--scenarios', type=str, nargs='+', choices=SCENARIOS, help='noise mechanisms (default: both)')
        r.add_argument('--budgets', type=int, nargs='+', help='review budgets; 0 is always added (default: 25 50 100)')
        r.add_argument('--draws', type=int, help=f'independent draws (default {RUN_DEFAULTS["draws"]})')
        r.add_argument('--start-seed', type=int, help=f'first seed (default {RUN_DEFAULTS["start_seed"]})')
        r.add_argument('--workers', type=int, help=f'parallel processes (default {RUN_DEFAULTS["workers"]})')

    def parseArgs(self):
        a, err = self._args, self._argParser.error
        a.params = {}
        for item in a.param:
            key, sep, value = item.partition('=')
            if not sep or not key:
                err(f'--param expects KEY=VALUE, got "{item}"')
            try:
                a.params[key] = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                a.params[key] = value
        if a.list:
            return

        # The chosen data loader, built from the data settings given (the rest keep their registered defaults).
        specs, entry = DataFactory.paramSpecs(), DataFactory.entry(a.data)
        settings = {name: getattr(a, name) for name in specs if getattr(a, name) is not None}
        rejected = [n for n in settings if n not in entry.defaults]
        if rejected:
            err(f'"{a.data}" does not accept ' + ', '.join(specs[n].flag for n in rejected)
                + f' (it accepts: {", ".join(specs[n].flag for n in entry.defaults) or "nothing"})')
        a.loader = DataFactory.create(a.data, **settings)
        a.suppliedRunner = entry.suppliedRunner
        a.project = 1
        a.include_student = True

        runGiven = [k for k in RUN_DEFAULTS if getattr(a, k) is not None]
        if a.suppliedRunner:
            if runGiven:
                err(f'"{a.data}" runs through the supplied runner (fixed seeds and budgets); not allowed: '
                    + ', '.join('--' + k.replace('_', '-') for k in runGiven))
            a.rankAlgo = list(dict.fromkeys(a.rankAlgo or [RankFactory.DEFAULT_ID]))
            return

        for k, v in RUN_DEFAULTS.items():
            if getattr(a, k) is None:
                setattr(a, k, list(v) if isinstance(v, list) else v)

        a.rankAlgo = list(dict.fromkeys(a.rankAlgo or RankFactory.comparableIds()))
        if a.draws < 1 or a.workers < 1:
            err('--draws and --workers must be >= 1')
        try:                                                   # fail fast on impossible settings
            a.loader.validate(a.start_seed, a.scenarios[0])
            data, _ = a.loader.load(a.start_seed, a.scenarios[0])
        except ValueError as e:
            err(str(e))
        n = data['X_train'].shape[1]
        if any(b < 0 or b > n for b in a.budgets):
            err(f'--budgets must be between 0 and the training size ({n})')
