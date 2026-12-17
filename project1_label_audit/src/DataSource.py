from enum import Enum


# DataSource: Enum for the kinds of data a loader provides
class DataSource(Enum):
    PROJECT = 'project'        # the supplied project files (fixed seeds, evaluated by the supplied runner)
    GENERATOR = 'generator'    # the project's data-generating mechanism, re-run with chosen settings
    REAL = 'real'              # a real dataset with the project's two noise mechanisms injected

    def __str__(self) -> str:
        return self.value

    # fromStr: accept a member, its value or name
    @classmethod
    def fromStr(cls, value) -> 'DataSource':
        if isinstance(value, cls):
            return value

        text = str(value).strip()
        for member in cls:
            if text == member.value or text.upper() == member.name:
                return member

        raise ValueError(f'Unknown data source "{value}". Choose from: {", ".join(m.value for m in cls)}')
