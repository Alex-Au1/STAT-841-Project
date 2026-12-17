import importlib
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .RankAlgo import RankAlgo
from .RankStrategy import BaseRankStrategy


# StrategyBuilder: a strategy's build classmethod, e.g. DummyStrategy.build, called as builder(**params)
StrategyBuilder = Callable[..., BaseRankStrategy]


# StrategyEntry: everything recorded when a strategy is registered
@dataclass(frozen=True)
class StrategyEntry:
    strategyId: str
    algo: RankAlgo
    builder: StrategyBuilder
    description: str = ''
    defaultParams: Dict[str, Any] = field(default_factory=dict)
    isReference: bool = False   # the method other rules are compared with in paired differences


# RankFactory: Factory for handling ranking algorithms
class RankFactory:
    ENV_VAR = 'P1_RANK_ALGO'
    DEFAULT_ID = 'dummy'
    _ID_PATTERN = re.compile(r'^[A-Za-z0-9_.-]+$')  # ids are also used in output folder names

    _registry: Dict[str, StrategyEntry] = {}
    _loaded = False
    _active: Optional[BaseRankStrategy] = None

    # register: add a strategy
    @classmethod
    def register(cls, strategyId: str, algo: RankAlgo, builder: StrategyBuilder, description: str = '',
                 defaultParams: Optional[Dict[str, Any]] = None, isReference: bool = False) -> StrategyEntry:

        if not isinstance(strategyId, str) or not cls._ID_PATTERN.match(strategyId):
            raise ValueError(f'Strategy id must be a non-empty string of letters, digits, "_", "." or "-", '
                             f'got {strategyId!r}')
        if not isinstance(algo, RankAlgo):
            raise TypeError(f'register() expects a RankAlgo member, got {algo!r}')
        if not callable(builder):
            raise TypeError(f'register() expects a build classmethod, e.g. YourStrategy.build, got {builder!r}')

        if strategyId in cls._registry:
            raise ValueError(f'Strategy id "{strategyId}" is already registered '
                             f'({cls._registry[strategyId].builder.__qualname__})')
        if isReference and any(e.isReference for e in cls._registry.values()):
            raise ValueError(f'Only one strategy can be the reference; "{cls.reference()}" already is')
        entry = StrategyEntry(strategyId, algo, builder, description, dict(defaultParams or {}), isReference)

        cls._registry[strategyId] = entry
        return entry

    @classmethod
    def _load(cls):
        if cls._loaded:
            return
        cls._loaded = True
        importlib.import_module(f'{__package__}.strategies')
        registered = {e.algo for e in cls._registry.values()}
        missing = [a.value for a in RankAlgo if a not in registered]
        if missing:
            raise RuntimeError(f'RankAlgo members with no registered strategy: {", ".join(missing)}')

    # ids: registered strategy ids in registration order, optionally only those for one RankAlgo
    @classmethod
    def ids(cls, algo: Optional[RankAlgo] = None) -> List[str]:
        cls._load()
        return [i for i, e in cls._registry.items() if algo is None or e.algo is algo]

    # comparableIds: every strategy worth comparing, i.e. all but the placeholder (RankAlgo.DUMMY)
    @classmethod
    def comparableIds(cls) -> List[str]:
        return [i for i in cls.ids() if cls._registry[i].algo is not RankAlgo.DUMMY]

    # reference: id of the strategy registered with isReference=True (paired comparisons are against it)
    @classmethod
    def reference(cls) -> str:
        cls._load()
        refs = [i for i, e in cls._registry.items() if e.isReference]
        if len(refs) != 1:
            raise RuntimeError(f'Exactly one strategy must be registered with isReference=True, found {refs}')
        return refs[0]

    @classmethod
    def entry(cls, strategyId: str) -> StrategyEntry:
        cls._load()
        if strategyId not in cls._registry:
            raise KeyError(f'Unknown strategy id "{strategyId}". Registered: {", ".join(cls._registry)}')
        return cls._registry[strategyId]

    @classmethod
    def describe(cls) -> str:
        cls._load()
        lines = []
        for e in cls._registry.values():
            params = f'  {e.defaultParams}' if e.defaultParams else ''
            ref = ' (reference)' if e.isReference else ''
            lines.append(f'  {e.strategyId:<16} [{e.algo}]{ref} {e.description}{params}')
        return '\n'.join(lines)

    # create: build the strategy registered under strategyId by calling its builder
    @classmethod
    def create(cls, strategyId: str, **params) -> BaseRankStrategy:
        e = cls.entry(strategyId)
        strategy = e.builder(**{**e.defaultParams, **params})
        if not isinstance(strategy, BaseRankStrategy):
            raise TypeError(f'Builder {e.builder.__qualname__} for "{e.strategyId}" returned '
                            f'{type(strategy).__name__}, not a BaseRankStrategy')

        strategy.strategyId = e.strategyId
        strategy.algo = e.algo
        return strategy

    @classmethod
    def setActive(cls, strategyId: str, **params) -> BaseRankStrategy:
        cls._active = cls.create(strategyId, **params)
        return cls._active

    @classmethod
    def getActive(cls) -> BaseRankStrategy:
        if cls._active is None:
            cls.setActive(os.environ.get(cls.ENV_VAR, cls.DEFAULT_ID))
        return cls._active
