from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

from .DataSource import DataSource

SCENARIOS = ('asymmetric', 'boundary')


# ParamSpec: one setting a data loader accepts. The CLI turns it into a --flag (n_train -> --n-train).
@dataclass(frozen=True)
class ParamSpec:
    name: str
    default: Any
    type: type
    help: str = ''
    choices: Optional[Sequence[Any]] = None

    @property
    def flag(self) -> str:
        return '--' + self.name.replace('_', '-')


# BaseDataLoader: Base class for loading some data
class BaseDataLoader(ABC):
    def __init__(self, **params):
        self.params = params
        self.dataId: str = None          # unique registered id, set by DataFactory.create
        self.source: DataSource = None   # set by DataFactory.create
        self.defaults: Dict[str, Any] = {}  # the registered defaults, set by DataFactory.create

    # build: construct this loader from its params. Each loader implements it and registers it with
    # DataFactory.register('your_id', DataSource.X, YourLoader.build, params=[ParamSpec(...)], ...).
    @classmethod
    @abstractmethod
    def build(cls, **params) -> 'BaseDataLoader':
        """Return a new instance of this loader built from params."""

    @abstractmethod
    def load(self, seed: int, scenario: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Return (data, oracle) for one draw."""

    # validate: raise ValueError if the settings cannot produce data (checked before a run starts)
    def validate(self, seed: int, scenario: str = SCENARIOS[0]):
        self.load(seed, scenario)

    # describe: one line for figure titles (every setting)
    def describe(self) -> str:
        shown = {k: v for k, v in self.params.items() if v is not None}
        return f'{self.dataId}: ' + ', '.join(f'{k}={_fmt(v)}' for k, v in shown.items()) if shown else self.dataId

    # tag: short name for output folders: the id plus every setting that differs from its default
    def tag(self) -> str:
        changed = [f'{k}{_fmt(v)}' for k, v in self.params.items() if v != self.defaults.get(k)]
        return '_'.join([self.dataId, *changed])


def _fmt(v):
    return f'{v:g}' if isinstance(v, float) else str(v)
