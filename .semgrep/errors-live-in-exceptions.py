class BaseProblem(Exception):
    pass


# ruleid: errors-live-in-exceptions
class UpstreamError(BaseProblem):
    pass


# ok: errors-live-in-exceptions
class _RefusedError(BaseProblem):
    pass


# ok: errors-live-in-exceptions
class Client:
    pass
