class FakeServer:
    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    def handle(self, message: dict[str, str]) -> None:
        # ruleid: no-assert-in-fake
        assert message["domain"] == "light"
        self.calls.append(message)


class TestServer:
    def test_records_the_call(self) -> None:
        fake = FakeServer()
        fake.calls.append({"domain": "light"})
        # ok: no-assert-in-fake
        assert fake.calls == [{"domain": "light"}]


def test_plain() -> None:
    # ok: no-assert-in-fake
    assert FakeServer().calls == []
