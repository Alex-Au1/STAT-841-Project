import importlib
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List

from .DataLoader import BaseDataLoader, ParamSpec
from .DataSource import DataSource


# LoaderBuilder: a loader's build classmethod, e.g. SyntheticDataLoader.build, called as builder(**params)
LoaderBuilder = Callable[..., BaseDataLoader]


# DataEntry: everything recorded when a data loader is registered
@dataclass(frozen=True)
class DataEntry:
    dataId: str
    source: DataSource
    builder: LoaderBuilder
    description: str = ''
    params: List[ParamSpec] = field(default_factory=list)
    suppliedRunner: bool = False   # evaluated by the supplied runner (p1.py: fixed seeds and budgets)

    @property
    def defaults(self) -> Dict[str, object]:
        return {p.name: p.default for p in self.params}


# DataFactory: Factory for handling data loaders (same pattern as RankFactory)
class DataFactory:
    DEFAULT_ID = 'official'
    _ID_PATTERN = re.compile(r'^[A-Za-z0-9_.-]+$')  # ids are also used in output folder names

    _registry: Dict[str, DataEntry] = {}
    _loaded = False

    # register: add a data loader
    @classmethod
    def register(cls, dataId: str, source: DataSource, builder: LoaderBuilder, description: str = '',
                 params: List[ParamSpec] = (), suppliedRunner: bool = False) -> DataEntry:
        if not isinstance(dataId, str) or not cls._ID_PATTERN.match(dataId):
            raise ValueError(f'Data id must be a non-empty string of letters, digits, "_", "." or "-", got {dataId!r}')
        if not isinstance(source, DataSource):
            raise TypeError(f'register() expects a DataSource member, got {source!r}')
        if not callable(builder):
            raise TypeError(f'register() expects a build classmethod, e.g. YourLoader.build, got {builder!r}')
        if dataId in cls._registry:
            raise ValueError(f'Data id "{dataId}" is already registered ({cls._registry[dataId].builder.__qualname__})')
        known = {q.name: q for e in cls._registry.values() for q in e.params}
        for p in params:
            other = known.get(p.name)
            if other is not None and other.type is not p.type:
                raise TypeError(f'Data parameter "{p.name}" is {other.type.__name__} elsewhere, {p.type.__name__} here')
        entry = DataEntry(dataId, source, builder, description, list(params), suppliedRunner)
        cls._registry[dataId] = entry
        return entry

    @classmethod
    def _load(cls):
        if cls._loaded:
            return
        cls._loaded = True
        importlib.import_module(f'{__package__}.data')
        registered = {e.source for e in cls._registry.values()}
        missing = [s.value for s in DataSource if s not in registered]
        if missing:
            raise RuntimeError(f'DataSource members with no registered loader: {", ".join(missing)}')

    # ids: registered data ids in registration order
    @classmethod
    def ids(cls) -> List[str]:
        cls._load()
        return list(cls._registry)

    @classmethod
    def entry(cls, dataId: str) -> DataEntry:
        cls._load()
        if dataId not in cls._registry:
            raise KeyError(f'Unknown data id "{dataId}". Registered: {", ".join(cls._registry)}')
        return cls._registry[dataId]

    # paramSpecs: every data parameter any loader accepts, by name (first registration wins for help text)
    @classmethod
    def paramSpecs(cls) -> Dict[str, ParamSpec]:
        cls._load()
        specs = {}
        for e in cls._registry.values():
            for p in e.params:
                specs.setdefault(p.name, p)
        return specs

    # accepting: ids of the loaders that accept a parameter
    @classmethod
    def accepting(cls, name: str) -> List[str]:
        return [i for i, e in cls._registry.items() if any(p.name == name for p in e.params)]

    @classmethod
    def describe(cls) -> str:
        cls._load()
        lines = []
        for e in cls._registry.values():
            params = ', '.join(f'{p.name}={p.default}' for p in e.params)
            lines.append(f'  {e.dataId:<16} [{e.source}] {e.description}' + (f'  ({params})' if params else ''))
        return '\n'.join(lines)

    # create: build the loader registered under dataId; unknown params are an error, missing ones get defaults
    @classmethod
    def create(cls, dataId: str, **params) -> BaseDataLoader:
        e = cls.entry(dataId)
        unknown = [k for k in params if k not in e.defaults]
        if unknown:
            raise ValueError(f'"{dataId}" does not accept: {", ".join(unknown)}. '
                             f'It accepts: {", ".join(e.defaults) or "nothing"}')
        loader = e.builder(**{**e.defaults, **params})
        if not isinstance(loader, BaseDataLoader):
            raise TypeError(f'Builder {e.builder.__qualname__} for "{e.dataId}" returned '
                            f'{type(loader).__name__}, not a BaseDataLoader')
        loader.dataId = e.dataId
        loader.source = e.source
        loader.defaults = e.defaults
        return loader
