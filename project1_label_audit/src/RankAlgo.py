from enum import Enum


# RankAlgo: Enum for the supported rank algorithms
class RankAlgo(Enum):
    DUMMY = 'dummy'
    BASELINE = 'baseline'
    HYBRID = 'hybrid'
    EVC = 'evc'

    def __str__(self) -> str:
        return self.value

    # fromStr: accept a member, its value ('dummy') or its name ('DUMMY')
    @classmethod
    def fromStr(cls, value) -> 'RankAlgo':
        if isinstance(value, cls):
            return value
        text = str(value).strip()
        for member in cls:
            if text == member.value or text.upper() == member.name:
                return member
        raise ValueError(f'Unknown rank algorithm "{value}". Choose from: {", ".join(m.value for m in cls)}')
