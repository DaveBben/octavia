from dataclasses import dataclass


@dataclass(frozen=True)
class Switch:
    # ruleid: frozen-dataclass-mutable-field
    areas: list[str]
    state: str


@dataclass(frozen=True, slots=True)
class Registry:
    # ruleid: frozen-dataclass-mutable-field
    lights: dict[str, str]
    # ok: frozen-dataclass-mutable-field
    names: tuple[str, ...]


@dataclass
class Draft:
    # ok: frozen-dataclass-mutable-field
    areas: list[str]
