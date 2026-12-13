from dataclasses import dataclass


@dataclass(frozen=True)
class Area:
    area_id: str
    name: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Light:
    entity_id: str
    area_id: str | None  # its own area, else its device's; None if in no area


@dataclass(frozen=True)
class Registry:
    areas: tuple[Area, ...] = ()
    lights: tuple[Light, ...] = ()
