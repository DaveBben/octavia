import json


class AppError(Exception):
    pass


def parse(text: str) -> object:
    # ruleid: no-broad-except-rewrap
    try:
        return json.loads(text)
    except Exception as error:
        raise AppError("could not parse") from error


def parse_own_first(text: str) -> object:
    # ok: no-broad-except-rewrap
    try:
        return json.loads(text)
    except AppError:
        raise
    except Exception as error:
        raise AppError("could not parse") from error


def parse_named(text: str) -> object:
    # ok: no-broad-except-rewrap
    try:
        return json.loads(text)
    except ValueError as error:
        raise AppError("could not parse") from error
