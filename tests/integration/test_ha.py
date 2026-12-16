"""The Home Assistant client against a fake of its WebSocket API, on localhost."""

import asyncio
import contextlib
import inspect
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Literal

import anyio.lowlevel
import pytest
import websockets
from websockets.asyncio.server import Server, ServerConnection, serve

from octavia.exceptions import HAUnreachableError, OctaviaError
from octavia.ha import HomeAssistant, SwitchResult
from octavia.registry import Area, Light, Registry

pytestmark = pytest.mark.integration

TOKEN = "a-long-lived-token"
SWITCH_TIMEOUT_S = 0.6
CONNECT_TIMEOUT_S = 0.2  # for the tests that sit one out
COMMAND_TIMEOUT_S = 0.2

# The living room has 4 lights: three with their own area, one that takes its
# device's. The kitchen counter light has its own area and a device in the
# living room, so its own wins. The porch and hall lights are in no area.
CEILING, SOFA, FLOOR_LAMP, SHELF = (
    "light.ceiling",
    "light.sofa",
    "light.floor_lamp",
    "light.shelf",
)
# Unsorted on purpose: results must follow the order asked.
LIVING_ROOM = [SOFA, SHELF, CEILING, FLOOR_LAMP]
COUNTER = "light.counter"
YAML_LAMP = "light.yaml_lamp"  # defined in YAML: no unique_id, so no registry entry

AREAS: list[dict[str, Any]] = [
    {"area_id": "living_room", "name": "Living Room", "aliases": ["lounge"]},
    {"area_id": "kitchen", "name": "Kitchen", "aliases": []},
]
DEVICES: list[dict[str, Any]] = [
    {"id": "dev_shelf", "area_id": "living_room", "name": "Shelf lamp"},
    {"id": "dev_hall", "area_id": None, "name": "Hall lamp"},
]
ENTITIES: list[dict[str, Any]] = [
    {"entity_id": CEILING, "area_id": "living_room", "device_id": None},
    {"entity_id": SOFA, "area_id": "living_room", "device_id": None},
    {"entity_id": FLOOR_LAMP, "area_id": "living_room", "device_id": None},
    {"entity_id": SHELF, "area_id": None, "device_id": "dev_shelf"},
    {"entity_id": COUNTER, "area_id": "kitchen", "device_id": "dev_shelf"},
    {"entity_id": "light.porch", "area_id": None, "device_id": None},
    {"entity_id": "light.hall", "area_id": None, "device_id": "dev_hall"},
    {"entity_id": "sensor.living_temp", "area_id": "living_room", "device_id": None},
    # Switched off in Home Assistant: listed in the registry, with no state.
    {
        "entity_id": "light.old_lamp",
        "area_id": "living_room",
        "device_id": None,
        "disabled_by": "user",
    },
    {
        "entity_id": "light.old_strip",
        "area_id": "living_room",
        "device_id": None,
        "disabled_by": "integration",
    },
]


def living_room_registry() -> Registry:
    return Registry(
        areas=(
            Area("living_room", "Living Room", ("lounge",)),
            Area("kitchen", "Kitchen"),
        ),
        lights=(
            Light(CEILING, "living_room"),
            Light(SOFA, "living_room"),
            Light(FLOOR_LAMP, "living_room"),
            Light(SHELF, "living_room"),
            Light(COUNTER, "kitchen"),
            Light("light.porch", None),
            Light("light.hall", None),
            Light(YAML_LAMP, None),
        ),
    )


def ordered(registry: Registry) -> tuple[list[Area], list[Light]]:
    """The registry with its lists sorted: the order Home Assistant lists in is not a rule."""
    return (
        sorted(registry.areas, key=lambda a: a.area_id),
        sorted(registry.lights, key=lambda light: light.entity_id),
    )


class FakeHA:
    """Home Assistant's WebSocket API: auth, the registry lists, states, light services, events.

    Like the real one it refuses a wrong token. It records every command in
    `commands`; the `fake` fixture checks the service calls among them.
    """

    def __init__(self) -> None:
        self.areas = [dict(a) for a in AREAS]
        self.devices = [dict(d) for d in DEVICES]
        self.entities = [dict(e) for e in ENTITIES]
        self.states = {
            CEILING: "off",
            SOFA: "off",
            FLOOR_LAMP: "off",
            SHELF: "off",
            COUNTER: "off",
            "light.porch": "off",
            "light.hall": "off",
            YAML_LAMP: "off",  # in the state machine, not in the entity registry
        }
        self.stuck: set[str] = set()  # takes the call, never changes
        self.dies: set[str] = set()  # goes unavailable on the call
        self.delays: dict[str, float] = {}  # seconds before the change shows
        self.bystander: str | None = None  # also switched on by any call
        self.drop_on_call = False
        self.reply_delay = 0.0  # seconds before a service call is answered
        self.late_replies: list[int] = []  # ids of the calls answered after it
        self.refuse_call = False  # does the call, then answers success: false
        self.ignore: set[str] = set()  # command types it never answers
        # The notify services it has; any other is refused, as the real one does.
        self.notify_services = {"mobile_app_daves_phone", "family_tablet"}
        self.silent_auth = False  # upgrades the connection, then says nothing
        self.padding = 0  # extra unrelated states in get_states, 400 bytes each
        # (entity, state) changes made just before the next get_states is answered.
        self.before_states: list[tuple[str, str]] = []
        self._last_id: dict[ServerConnection, int] = {}
        self.commands: list[dict[str, Any]] = []
        self.port = 0
        self._server: Server | None = None
        self._subs: dict[ServerConnection, dict[int, str]] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/api/websocket"

    async def start(self) -> None:
        self._server = await serve(self._handle, "127.0.0.1", self.port)
        self.port = self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def emit(self, event_type: str, data: dict[str, Any] | None = None) -> None:
        for ws, subs in list(self._subs.items()):
            for sub_id, wanted in list(subs.items()):
                if wanted == event_type:
                    event = {"event_type": event_type, "data": data or {}}
                    message = {"id": sub_id, "type": "event", "event": event}
                    with contextlib.suppress(websockets.ConnectionClosed):
                        await ws.send(json.dumps(message))

    async def _set(self, entity_id: str, new: str) -> None:
        old = self.states.get(entity_id)
        self.states[entity_id] = new
        data = {
            "entity_id": entity_id,
            "old_state": {"entity_id": entity_id, "state": old},
            "new_state": {"entity_id": entity_id, "state": new},
        }
        await self.emit("state_changed", data)

    async def _set_later(self, delay: float, entity_id: str, new: str) -> None:
        await asyncio.sleep(delay)
        await self._set(entity_id, new)

    async def _handle(self, ws: ServerConnection) -> None:
        if self.silent_auth:
            await ws.wait_closed()
            return
        await ws.send(json.dumps({"type": "auth_required"}))
        auth = json.loads(await ws.recv())
        if auth.get("access_token") != TOKEN:
            await ws.send(json.dumps({"type": "auth_invalid"}))
            return
        await ws.send(json.dumps({"type": "auth_ok"}))
        self._subs[ws] = {}
        try:
            async for raw in ws:
                message = json.loads(raw)
                self.commands.append(message)
                await self._dispatch(ws, message)
        finally:
            self._subs.pop(ws, None)

    async def _dispatch(self, ws: ServerConnection, message: dict[str, Any]) -> None:
        if message["type"] in self.ignore:
            return
        error = self._error(ws, message)
        if message["type"] == "get_states":
            for entity_id, new in self.before_states:
                await self._set(entity_id, new)
            self.before_states = []
        light = message["type"] == "call_service" and message["domain"] == "light"
        if error is None and light:
            if self.drop_on_call:
                await ws.close()
                return
            await self._call(message)
            if self.refuse_call:
                error = "home_assistant_error"
            elif self.reply_delay:  # the service call is slow to finish
                task = asyncio.create_task(self._reply_later(ws, message["id"]))
                self._tasks.add(task)
                return
        reply: dict[str, object] = {"id": message["id"], "type": "result"}
        if error:
            reply |= {"success": False, "error": {"code": error, "message": error}}
        else:
            reply |= {"success": True, "result": self._result(ws, message)}
        await ws.send(json.dumps(reply))

    def _error(self, ws: ServerConnection, message: dict[str, Any]) -> str | None:
        if message["id"] <= self._last_id.get(ws, 0):  # as the real one refuses
            return "id_reuse"
        self._last_id[ws] = message["id"]
        if message["type"] == "call_service" and message["domain"] == "notify":
            known_service = message["service"] in self.notify_services
            return None if known_service else "service_not_found"
        known = {"subscribe_events", "unsubscribe_events", "get_states", "call_service"}
        if message["type"] in known or message["type"].startswith("config/"):
            return None
        return "unknown_command"

    def _result(self, ws: ServerConnection, message: dict[str, Any]) -> object:
        kind = message["type"]
        if kind == "subscribe_events":
            self._subs[ws][message["id"]] = message["event_type"]
        elif kind == "unsubscribe_events":
            self._subs[ws].pop(message["subscription"], None)
        elif kind == "get_states":
            states = [{"entity_id": e, "state": s} for e, s in self.states.items()]
            states.append({"entity_id": "sensor.living_temp", "state": "21.5"})
            return states + [
                {"entity_id": f"sensor.pad_{n}", "state": "x" * 400}
                for n in range(self.padding)
            ]
        lists = {
            "config/area_registry/list": self.areas,
            "config/entity_registry/list": self.entities,
            "config/device_registry/list": self.devices,
        }
        return lists.get(kind)

    async def _reply_later(self, ws: ServerConnection, message_id: int) -> None:
        await asyncio.sleep(self.reply_delay)
        self.late_replies.append(message_id)
        reply = {"id": message_id, "type": "result", "success": True, "result": None}
        with contextlib.suppress(websockets.ConnectionClosed):
            await ws.send(json.dumps(reply))

    async def _call(self, message: dict[str, Any]) -> None:
        target = {**message.get("service_data", {}), **message.get("target", {})}
        ids = target["entity_id"]
        for entity_id in [ids] if isinstance(ids, str) else ids:
            if entity_id in self.stuck or self.states.get(entity_id) == "unavailable":
                continue
            new = (
                "unavailable"
                if entity_id in self.dies
                else message["service"].removeprefix("turn_")
            )
            if delay := self.delays.get(entity_id):
                task = asyncio.create_task(self._set_later(delay, entity_id, new))
                self._tasks.add(task)
            else:
                await self._set(entity_id, new)
        if self.bystander:
            await self._set(self.bystander, "on")

    def calls(self) -> list[dict[str, Any]]:
        return [c for c in self.commands if c["type"] == "call_service"]


def assert_only_lights_were_called_by_entity_id(fake: FakeHA) -> None:
    for call in fake.calls():
        if call["domain"] == "notify":  # the owner's alerts (owner, 2026-12-15)
            continue
        assert call["domain"] == "light"
        target = {**call.get("service_data", {}), **call.get("target", {})}
        assert "area_id" not in target
        assert "device_id" not in target


@pytest.fixture
async def fake() -> AsyncIterator[FakeHA]:
    ha = FakeHA()
    await ha.start()
    yield ha
    await ha.stop()
    # Here, not in the fake: an assert in its task only drops the connection.
    assert_only_lights_were_called_by_entity_id(ha)


Connect = Callable[..., Awaitable[HomeAssistant]]


@pytest.fixture
async def connect() -> AsyncIterator[Connect]:
    """Make a client against a URL, connected, with timings short enough for a test."""
    clients: list[HomeAssistant] = []

    async def make(
        url: str,
        *,
        connect_timeout_s: float = HomeAssistant.connect_timeout_s,
        **options: float,
    ) -> HomeAssistant:
        settings = {
            "switch_timeout_s": SWITCH_TIMEOUT_S,
            "refresh_interval_s": 3600.0,
            "reconnect_delay_s": 0.05,
            **options,
        }
        ha = HomeAssistant(url, TOKEN, **settings)
        ha.connect_timeout_s = connect_timeout_s
        clients.append(ha)
        await ha.connect()  # does not raise when Home Assistant is down
        return ha

    yield make
    for ha in clients:
        await ha.aclose()


async def assert_eventually(check: Callable[[], bool], within: float = 3.0) -> None:
    deadline = time.monotonic() + within
    while not check():
        assert time.monotonic() < deadline, f"not true after {within} s"
        await asyncio.sleep(0.01)


async def switch_once_back(
    ha: HomeAssistant, ids: list[str], state: Literal["on", "off"]
) -> SwitchResult:
    """Switch, retrying while the client reconnects in the background."""
    async with asyncio.timeout(3.0):
        while True:
            try:
                return await ha.switch(ids, state)
            except HAUnreachableError:
                await asyncio.sleep(0.01)


# --- AC-17: the registry ---------------------------------------------------


@pytest.mark.anyio
async def test_the_registry_has_the_areas_and_the_lights_with_their_areas(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url)

    assert ordered(ha.registry) == ordered(living_room_registry())


def add_office(fake: FakeHA) -> None:
    fake.areas.append({"area_id": "office", "name": "Office", "aliases": []})
    for name in ("desk", "window"):
        fake.entities.append(
            {
                "entity_id": f"light.office_{name}",
                "area_id": "office",
                "device_id": None,
            }
        )


def new_entity(fake: FakeHA) -> None:
    fake.entities.append(
        {"entity_id": "light.attic", "area_id": "kitchen", "device_id": None}
    )


def move_device(fake: FakeHA) -> None:
    fake.devices[0]["area_id"] = "kitchen"  # the shelf lamp's device


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("event", "change", "expected"),
    [
        ("area_registry_updated", add_office, Light("light.office_desk", "office")),
        ("entity_registry_updated", new_entity, Light("light.attic", "kitchen")),
        ("device_registry_updated", move_device, Light(SHELF, "kitchen")),
    ],
)
async def test_each_registry_event_makes_the_client_read_the_registry_again(
    fake: FakeHA,
    connect: Connect,
    event: str,
    change: Callable[[FakeHA], None],
    expected: Light,
) -> None:
    ha = await connect(
        fake.url
    )  # the 60 s fallback is far off: only the event can do it

    change(fake)
    await fake.emit(event)

    await assert_eventually(lambda: expected in ha.registry.lights)


@pytest.mark.anyio
async def test_an_office_added_then_renamed_to_study_follows_in_the_registry(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url)

    add_office(fake)
    await fake.emit("area_registry_updated")
    await fake.emit("entity_registry_updated")
    await assert_eventually(lambda: Area("office", "Office") in ha.registry.areas)
    in_office = {
        light.entity_id for light in ha.registry.lights if light.area_id == "office"
    }
    assert in_office == {"light.office_desk", "light.office_window"}

    fake.areas[-1]["name"] = "Study"
    await fake.emit("area_registry_updated")
    await assert_eventually(lambda: Area("office", "Study") in ha.registry.areas)

    assert Area("office", "Office") not in ha.registry.areas
    assert len([a for a in ha.registry.areas if a.area_id == "office"]) == 1


@pytest.mark.anyio
async def test_the_registry_is_read_again_on_its_own_when_no_event_comes(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url, refresh_interval_s=0.1)

    add_office(fake)  # no event is sent

    await assert_eventually(lambda: Area("office", "Office") in ha.registry.areas)


@pytest.mark.anyio
async def test_a_light_that_only_the_state_machine_knows_joins_the_registry_with_no_area(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url, refresh_interval_s=0.1)
    fake.states["light.late_yaml"] = "on"  # no registry event for a YAML light

    await assert_eventually(
        lambda: Light("light.late_yaml", None) in ha.registry.lights
    )

    assert ha.registry.lights.count(Light("light.late_yaml", None)) == 1


@pytest.mark.anyio
async def test_a_registered_light_is_not_listed_twice_for_having_a_state(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url)

    entity_ids = [light.entity_id for light in ha.registry.lights]

    assert sorted(entity_ids) == sorted(set(entity_ids))
    assert Light(CEILING, "living_room") in ha.registry.lights


# --- AC-10: lights that don't respond ---------------------------------------


@pytest.mark.anyio
async def test_all_four_lights_turn_on_with_one_explicit_entity_id_call(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url)

    result = await ha.switch(LIVING_ROOM, "on")

    assert result == SwitchResult(
        changed=tuple(LIVING_ROOM), already=(), unresponsive=()
    )
    assert [fake.states[e] for e in LIVING_ROOM] == ["on"] * 4
    assert fake.states[COUNTER] == "off"
    [call] = fake.calls()
    assert (call["domain"], call["service"]) == ("light", "turn_on")
    assert sorted(call["target"]["entity_id"]) == sorted(LIVING_ROOM)


@pytest.mark.anyio
async def test_all_four_lights_turn_off_with_turn_off(
    fake: FakeHA, connect: Connect
) -> None:
    fake.states.update(dict.fromkeys(LIVING_ROOM, "on"))
    ha = await connect(fake.url)

    result = await ha.switch(LIVING_ROOM, "off")

    assert result == SwitchResult(
        changed=tuple(LIVING_ROOM), already=(), unresponsive=()
    )
    assert [fake.states[e] for e in LIVING_ROOM] == ["off"] * 4
    [call] = fake.calls()
    assert (call["domain"], call["service"]) == ("light", "turn_off")


@pytest.mark.anyio
async def test_two_lights_already_on_are_already_and_the_other_two_changed(
    fake: FakeHA, connect: Connect
) -> None:
    fake.states.update({SOFA: "on", CEILING: "on"})
    ha = await connect(fake.url)

    result = await ha.switch(LIVING_ROOM, "on")

    assert result == SwitchResult(
        changed=(SHELF, FLOOR_LAMP), already=(SOFA, CEILING), unresponsive=()
    )
    assert [fake.states[e] for e in LIVING_ROOM] == ["on"] * 4


@pytest.mark.anyio
async def test_lights_all_in_the_asked_state_are_all_already(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url)

    result = await ha.switch(LIVING_ROOM, "off")

    assert result == SwitchResult(
        changed=(), already=tuple(LIVING_ROOM), unresponsive=()
    )
    assert [fake.states[e] for e in LIVING_ROOM] == ["off"] * 4


@pytest.mark.anyio
async def test_an_unplugged_floor_lamp_is_unresponsive_and_the_other_three_turn_on(
    fake: FakeHA, connect: Connect
) -> None:
    fake.states[FLOOR_LAMP] = "unavailable"
    ha = await connect(fake.url)

    result = await ha.switch(LIVING_ROOM, "on")

    assert result == SwitchResult(
        changed=(SOFA, SHELF, CEILING), already=(), unresponsive=(FLOOR_LAMP,)
    )
    assert fake.states[FLOOR_LAMP] == "unavailable"
    assert [fake.states[e] for e in (SOFA, SHELF, CEILING)] == ["on"] * 3


@pytest.mark.anyio
async def test_a_light_that_goes_unavailable_on_the_call_is_unresponsive(
    fake: FakeHA, connect: Connect
) -> None:
    fake.dies = {SHELF}
    ha = await connect(fake.url)

    result = await ha.switch(LIVING_ROOM, "on")

    assert result == SwitchResult(
        changed=(SOFA, CEILING, FLOOR_LAMP), already=(), unresponsive=(SHELF,)
    )


@pytest.mark.anyio
async def test_a_light_that_takes_the_call_but_never_changes_is_unresponsive_after_the_timeout(
    fake: FakeHA, connect: Connect
) -> None:
    fake.stuck = {FLOOR_LAMP}
    ha = await connect(fake.url)
    started = time.monotonic()

    result = await ha.switch(LIVING_ROOM, "on")

    assert result == SwitchResult(
        changed=(SOFA, SHELF, CEILING), already=(), unresponsive=(FLOOR_LAMP,)
    )
    assert time.monotonic() - started >= SWITCH_TIMEOUT_S - 0.05


@pytest.mark.anyio
async def test_a_stuck_light_that_flickered_on_before_its_state_was_read_is_unresponsive(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url)
    fake.stuck = {SOFA}
    fake.before_states = [(SOFA, "on"), (SOFA, "off")]

    result = await ha.switch([SOFA], "on")

    assert result == SwitchResult(changed=(), already=(), unresponsive=(SOFA,))


@pytest.mark.anyio
async def test_a_light_that_was_unavailable_before_its_state_was_read_counts_when_it_turns_on(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url)
    fake.before_states = [(SOFA, "unavailable"), (SOFA, "off")]

    result = await ha.switch([SOFA], "on")

    assert result == SwitchResult(changed=(SOFA,), already=(), unresponsive=())


@pytest.mark.anyio
async def test_all_four_unresponsive_means_none_changed(
    fake: FakeHA, connect: Connect
) -> None:
    fake.stuck = set(LIVING_ROOM)
    ha = await connect(fake.url)

    result = await ha.switch(LIVING_ROOM, "on")

    assert result == SwitchResult(
        changed=(), already=(), unresponsive=tuple(LIVING_ROOM)
    )
    assert [fake.states[e] for e in LIVING_ROOM] == ["off"] * 4


@pytest.mark.anyio
async def test_a_light_that_answers_late_but_in_time_counts_and_one_past_the_timeout_does_not(
    fake: FakeHA, connect: Connect
) -> None:
    fake.delays = {SOFA: 0.2, SHELF: 1.5}
    ha = await connect(fake.url, switch_timeout_s=0.8)
    started = time.monotonic()

    result = await ha.switch(LIVING_ROOM, "on")

    assert result == SwitchResult(
        changed=(SOFA, CEILING, FLOOR_LAMP), already=(), unresponsive=(SHELF,)
    )
    assert time.monotonic() - started >= 0.75


@pytest.mark.anyio
async def test_lights_that_changed_while_the_service_call_was_still_running_count_when_the_time_runs_out(
    fake: FakeHA, connect: Connect
) -> None:
    fake.reply_delay = 1.5  # the call answers long after the 0.6 s
    fake.stuck = {FLOOR_LAMP}
    ha = await connect(fake.url)

    result = await ha.switch(LIVING_ROOM, "on")

    assert result == SwitchResult(
        changed=(SOFA, SHELF, CEILING), already=(), unresponsive=(FLOOR_LAMP,)
    )
    assert fake.late_replies == []  # it did not wait for the reply's 1.5 s


@pytest.mark.anyio
async def test_a_call_home_assistant_refuses_after_switching_three_lights_still_reports_them(
    fake: FakeHA, connect: Connect
) -> None:
    fake.refuse_call = True  # one light's integration raised; the others switched
    fake.stuck = {FLOOR_LAMP}
    fake.delays = {SOFA: 0.2}  # this one changes after the refusal came back
    ha = await connect(fake.url)

    result = await ha.switch(LIVING_ROOM, "on")

    assert result == SwitchResult(
        changed=(SOFA, SHELF, CEILING), already=(), unresponsive=(FLOOR_LAMP,)
    )


@pytest.mark.anyio
async def test_a_house_full_of_states_does_not_break_the_connection(
    fake: FakeHA, connect: Connect
) -> None:
    fake.padding = 4000  # a get_states answer of about 1.6 MB
    ha = await connect(fake.url)

    result = await ha.switch(LIVING_ROOM, "on")

    assert result == SwitchResult(
        changed=tuple(LIVING_ROOM), already=(), unresponsive=()
    )


@pytest.mark.anyio
async def test_the_living_room_lights_of_the_registry_all_switch_and_a_disabled_one_is_not_among_them(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url)
    in_room = [
        light.entity_id
        for light in ha.registry.lights
        if light.area_id == "living_room"
    ]

    result = await ha.switch(in_room, "on")

    assert sorted(in_room) == sorted(LIVING_ROOM)
    assert result.unresponsive == ()
    assert sorted(result.changed) == sorted(LIVING_ROOM)


@pytest.mark.anyio
async def test_losing_the_connection_while_a_light_is_still_pending_raises_unreachable(
    fake: FakeHA, connect: Connect
) -> None:
    fake.stuck = {FLOOR_LAMP}
    ha = await connect(fake.url, switch_timeout_s=1.5)

    async def stop_soon() -> None:
        await asyncio.sleep(0.3)
        await fake.stop()

    task = asyncio.create_task(stop_soon())
    with pytest.raises(HAUnreachableError):
        await ha.switch(LIVING_ROOM, "on")
    await task


@pytest.mark.anyio
async def test_a_home_assistant_that_stops_answering_after_connecting_is_given_up_on(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url)
    ha.command_timeout_s = COMMAND_TIMEOUT_S
    fake.ignore = {"get_states"}  # the registry read needs it too, so after connecting

    with pytest.raises(HAUnreachableError):
        await ha.switch(LIVING_ROOM, "on")

    assert fake.calls() == []


@pytest.mark.anyio
async def test_a_home_assistant_that_goes_silent_after_connecting_is_given_up_on_in_one_wait(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url)
    ha.command_timeout_s = COMMAND_TIMEOUT_S
    fake.ignore = {
        "subscribe_events",
        "get_states",
        "call_service",
        "unsubscribe_events",
    }

    switching = asyncio.ensure_future(ha.switch(LIVING_ROOM, "on"))
    await assert_eventually(lambda: fake.commands[-1]["type"] == "unsubscribe_events")
    # The unsubscribe has just arrived and will get no answer. A switch still
    # running now is waiting for one: a second wait.
    waits_for_the_unsubscribe = not switching.done()

    with pytest.raises(HAUnreachableError):
        await switching
    assert not waits_for_the_unsubscribe


@pytest.mark.anyio
async def test_a_service_call_answered_after_the_command_timeout_still_counts_the_lights_that_switched(
    fake: FakeHA, connect: Connect
) -> None:
    # As when an integration waits on an unplugged bulb: later than a command
    # may take, and inside the 0.6 s watch.
    fake.reply_delay = 2 * COMMAND_TIMEOUT_S
    fake.stuck = {FLOOR_LAMP}
    ha = await connect(fake.url)
    ha.command_timeout_s = COMMAND_TIMEOUT_S

    result = await ha.switch(LIVING_ROOM, "on")

    assert result == SwitchResult(
        changed=(SOFA, SHELF, CEILING), already=(), unresponsive=(FLOOR_LAMP,)
    )


@pytest.mark.anyio
async def test_a_server_that_upgrades_the_connection_then_says_nothing_is_given_up_on(
    fake: FakeHA, connect: Connect
) -> None:
    fake.silent_auth = True
    started = time.monotonic()

    ha = await connect(fake.url, connect_timeout_s=CONNECT_TIMEOUT_S)
    with pytest.raises(HAUnreachableError):
        await ha.switch(LIVING_ROOM, "on")

    assert time.monotonic() - started >= CONNECT_TIMEOUT_S - 0.01


def test_the_defaults_are_a_three_second_watch_and_a_sixty_second_refresh() -> None:
    parameters = inspect.signature(HomeAssistant).parameters

    assert parameters["switch_timeout_s"].default == 3.0
    assert parameters["refresh_interval_s"].default == 60.0


def test_by_default_connecting_and_each_command_get_two_seconds() -> None:
    assert HomeAssistant.connect_timeout_s == 2.0
    assert HomeAssistant.command_timeout_s == 2.0


@pytest.mark.anyio
async def test_a_light_outside_the_request_that_changes_meanwhile_is_not_in_the_result(
    fake: FakeHA, connect: Connect
) -> None:
    fake.bystander = COUNTER
    ha = await connect(fake.url)

    result = await ha.switch(LIVING_ROOM, "on")

    assert result == SwitchResult(
        changed=tuple(LIVING_ROOM), already=(), unresponsive=()
    )


@pytest.mark.anyio
async def test_it_subscribes_to_state_changes_before_it_calls_the_service(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url)
    before = len(fake.commands)

    await ha.switch(LIVING_ROOM, "on")

    sent = [(c["type"], c.get("event_type")) for c in fake.commands[before:]]
    # The first of the two to appear is the subscription.
    first_two = [
        s
        for s in sent
        if s in {("subscribe_events", "state_changed"), ("call_service", None)}
    ][:2]
    assert first_two == [("subscribe_events", "state_changed"), ("call_service", None)]


@pytest.mark.anyio
async def test_a_second_switch_after_the_first_reports_its_own_lights(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url)

    first = await ha.switch([SOFA, CEILING], "on")
    second = await ha.switch([CEILING, FLOOR_LAMP], "off")

    assert first == SwitchResult(changed=(SOFA, CEILING), already=(), unresponsive=())
    assert second == SwitchResult(
        changed=(CEILING,), already=(FLOOR_LAMP,), unresponsive=()
    )
    assert fake.states[SOFA] == "on"


# --- AC-11: Home Assistant can't be reached ---------------------------------


# --- Alerting: one notification through notify_service (Observability) ------


def notifications(fake: FakeHA) -> list[tuple[str, str, dict[str, Any]]]:
    return [
        (c["domain"], c["service"], c.get("service_data", {}))
        for c in fake.calls()
        if c["domain"] == "notify"
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("service", "name"),
    [
        ("notify.mobile_app_daves_phone", "mobile_app_daves_phone"),
        ("notify.family_tablet", "family_tablet"),
    ],
)
async def test_notify_calls_the_configured_notify_service_with_the_message(
    fake: FakeHA, connect: Connect, service: str, name: str
) -> None:
    ha = await connect(fake.url)

    await ha.notify(service, "Octavia: the model failed 3 requests in a row.")

    assert notifications(fake) == [
        (
            "notify",
            name,
            {"message": "Octavia: the model failed 3 requests in a row."},
        )
    ]
    assert [fake.states[e] for e in LIVING_ROOM] == ["off"] * 4


@pytest.mark.anyio
async def test_notify_with_home_assistant_down_raises_unreachable(
    fake: FakeHA, connect: Connect
) -> None:
    await fake.stop()
    ha = await connect(fake.url)

    with pytest.raises(HAUnreachableError):
        await ha.notify("notify.mobile_app_daves_phone", "Octavia: room audio lost.")


@pytest.mark.anyio
async def test_notify_to_a_service_home_assistant_does_not_have_raises_unreachable(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url)

    with pytest.raises(HAUnreachableError):
        await ha.notify("notify.mobile_app_old_phone", "Octavia: room audio lost.")


@pytest.mark.anyio
async def test_notify_from_a_home_assistant_that_never_answers_gives_up_after_the_command_timeout(
    fake: FakeHA, connect: Connect, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(HomeAssistant, "command_timeout_s", COMMAND_TIMEOUT_S)
    ha = await connect(fake.url)
    fake.ignore = {"call_service"}

    with pytest.raises(HAUnreachableError):
        async with asyncio.timeout(COMMAND_TIMEOUT_S * 4):
            await ha.notify("notify.mobile_app_daves_phone", "Octavia: lost.")


# already passing: HAUnreachableError is defined by the stub; this guards that it stays an OctaviaError
def test_ha_unreachable_is_an_octavia_error() -> None:
    assert issubclass(HAUnreachableError, OctaviaError)


@pytest.mark.anyio
async def test_nothing_listening_means_switch_raises_unreachable(
    fake: FakeHA, connect: Connect
) -> None:
    await fake.stop()
    ha = await connect(fake.url)

    with pytest.raises(HAUnreachableError):
        await ha.switch(LIVING_ROOM, "on")

    assert fake.calls() == []
    assert [fake.states[e] for e in LIVING_ROOM] == ["off"] * 4


@pytest.mark.anyio
async def test_restarting_home_assistant_raises_unreachable_then_the_client_reconnects(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url)
    await fake.stop()

    with pytest.raises(HAUnreachableError):
        await ha.switch(LIVING_ROOM, "on")
    assert [fake.states[e] for e in LIVING_ROOM] == ["off"] * 4
    assert ordered(ha.registry) == ordered(
        living_room_registry()
    )  # kept while it is down

    add_office(fake)  # changed while Octavia could not hear about it
    await fake.start()
    result = await switch_once_back(ha, LIVING_ROOM, "on")

    assert result == SwitchResult(
        changed=tuple(LIVING_ROOM), already=(), unresponsive=()
    )
    # The client can switch as soon as it is back, before it has read the registry again.
    await assert_eventually(lambda: Area("office", "Office") in ha.registry.areas)


@pytest.mark.anyio
async def test_losing_the_connection_while_waiting_for_the_lights_raises_unreachable(
    fake: FakeHA, connect: Connect
) -> None:
    fake.drop_on_call = True
    ha = await connect(fake.url)

    with pytest.raises(HAUnreachableError):
        await ha.switch(LIVING_ROOM, "on")


@pytest.mark.anyio
async def test_closing_the_client_while_a_switch_watches_its_lights_raises_unreachable(
    fake: FakeHA, connect: Connect
) -> None:
    fake.stuck = {SOFA}
    ha = await connect(fake.url, switch_timeout_s=5.0)
    switching = asyncio.ensure_future(ha.switch([SOFA], "on"))
    await assert_eventually(lambda: bool(fake.calls()))

    await ha.aclose()

    with pytest.raises(HAUnreachableError):
        await switching


@pytest.mark.anyio
async def test_closing_the_client_while_it_is_still_connecting_lets_connect_return(
    fake: FakeHA,
) -> None:
    fake.silent_auth = True
    ha = HomeAssistant(fake.url, TOKEN)
    connecting = asyncio.ensure_future(ha.connect())
    await anyio.lowlevel.checkpoint()  # connect() has started its connection

    await ha.aclose()

    finished, _ = await asyncio.wait({connecting}, timeout=0.5)
    assert finished == {connecting}


@pytest.mark.anyio
async def test_a_server_that_never_answers_is_given_up_on_after_the_connect_timeout(
    connect: Connect,
) -> None:
    async def silent(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        await reader.read()  # takes the opening request, until the client gives up
        writer.close()

    server = await asyncio.start_server(silent, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    started = time.monotonic()
    try:
        ha = await connect(
            f"ws://127.0.0.1:{port}/api/websocket", connect_timeout_s=CONNECT_TIMEOUT_S
        )
        with pytest.raises(HAUnreachableError):
            await ha.switch(LIVING_ROOM, "on")
    finally:
        server.close()

    assert time.monotonic() - started >= CONNECT_TIMEOUT_S - 0.01


# --- AC-11 at boot: Home Assistant down since Octavia started ----------------


@pytest.mark.anyio
async def test_the_registry_counts_as_read_only_once_home_assistant_has_answered(
    fake: FakeHA, connect: Connect
) -> None:
    await fake.stop()
    ha = await connect(fake.url)

    assert ha.registry_read is False
    assert ha.registry == Registry()

    await fake.start()
    await assert_eventually(lambda: ha.registry_read)
    assert ordered(ha.registry) == ordered(living_room_registry())


@pytest.mark.anyio
async def test_a_registry_once_read_stays_read_while_home_assistant_is_down(
    fake: FakeHA, connect: Connect
) -> None:
    ha = await connect(fake.url)
    assert ha.registry_read is True

    await fake.stop()
    with pytest.raises(HAUnreachableError):
        await ha.switch(LIVING_ROOM, "on")

    assert ha.registry_read is True


@pytest.mark.anyio
async def test_signing_in_without_the_registry_answered_is_not_a_registry_read(
    fake: FakeHA, connect: Connect, monkeypatch: pytest.MonkeyPatch
) -> None:
    # already passing: setting registry_read on sign-in rather than on the read fails it.
    monkeypatch.setattr(HomeAssistant, "command_timeout_s", COMMAND_TIMEOUT_S)
    fake.ignore = {"config/area_registry/list"}  # restarting: signs in, lists nothing

    ha = await connect(fake.url)

    assert ha.registry_read is False
