"""Home Assistant client: the area registry, and switching lights.

Raw WebSocket on `websockets`. One connection, kept up in the background; the
registry is read again on Home Assistant's registry events and every
`refresh_interval_s` as a fallback.
"""

import asyncio
import contextlib
import itertools
import json
import logging
from dataclasses import dataclass
from typing import Any, Literal

import websockets
from websockets.asyncio.client import ClientConnection

from octavia.exceptions import HAUnreachableError
from octavia.registry import Area, Light, Registry

logger = logging.getLogger(__name__)

_REGISTRY_EVENTS = (
    "area_registry_updated",
    "entity_registry_updated",
    "device_registry_updated",
)


class _RefusedError(HAUnreachableError):
    """Home Assistant is up and answered that it could not do the command."""


@dataclass(frozen=True)
class SwitchResult:
    changed: tuple[str, ...]  # reached the asked state while we watched
    already: tuple[str, ...]  # were in it before
    unresponsive: tuple[str, ...]  # unavailable, or not in it when the time ran out


class HomeAssistant:
    # Set on a client before connect() to change them. They are not constructor
    # options because the constructor already takes the 5 arguments ruff allows.
    connect_timeout_s = 2.0  # to open the connection and sign in, each attempt
    command_timeout_s = 2.0  # for the answer to one command

    def __init__(
        self,
        url: str,
        token: str,
        *,
        switch_timeout_s: float = 3.0,
        refresh_interval_s: float = 60.0,
        reconnect_delay_s: float = 1.0,
    ) -> None:
        self._url = url
        self._token = token
        self._switch_timeout_s = switch_timeout_s
        self._refresh_interval_s = refresh_interval_s
        self._reconnect_delay_s = reconnect_delay_s
        self._registry = Registry()
        self._registry_read = False
        self._ws: ClientConnection | None = None
        self._ids = itertools.count(1)
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._watchers: dict[int, asyncio.Queue[dict[str, Any] | None]] = {}
        self._registry_changed = asyncio.Event()
        self._first_attempt = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    @property
    def registry(self) -> Registry:
        """The last registry read; it stays while Home Assistant is down."""
        return self._registry

    @property
    def registry_read(self) -> bool:
        """Whether the registry has been read from Home Assistant at least once."""
        return self._registry_read

    async def connect(self) -> None:
        """Start the background connection and wait for its first attempt.

        Does not raise when Home Assistant is down: it keeps trying, and `switch`
        raises HAUnreachableError until it is back.
        """
        if self._task is None:
            self._task = asyncio.create_task(self._keep_connected())
        await self._first_attempt.wait()

    async def aclose(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        # Here, not in _keep_connected: a task cancelled before it starts runs nothing.
        self._lost()

    async def notify(self, service: str, message: str) -> None:
        """Send `message` through a notify service, such as notify.mobile_app_phone.

        Raises HAUnreachableError when Home Assistant cannot be reached, or refuses it.
        """
        domain, _, name = service.partition(".")
        await self._command(
            {
                "type": "call_service",
                "domain": domain,
                "service": name,
                "service_data": {"message": message},
            }
        )

    async def switch(
        self, entity_ids: list[str], state: Literal["on", "off"]
    ) -> SwitchResult:
        """Turn the lights on or off and watch up to `switch_timeout_s` for each to follow.

        Raises HAUnreachableError when Home Assistant cannot be reached, or the
        connection is lost while waiting.
        """
        sub_id = next(self._ids)
        events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._watchers[sub_id] = events
        try:
            # Subscribe first: a change that lands before the call returns is seen.
            await self._command(
                {"type": "subscribe_events", "event_type": "state_changed"},
                msg_id=sub_id,
            )
            return await self._switch(entity_ids, state, events)
        finally:
            del self._watchers[sub_id]
            # Sent, not awaited: Home Assistant may be the one not answering.
            if self._ws:
                with contextlib.suppress(websockets.ConnectionClosed):
                    await self._ws.send(
                        json.dumps(
                            {
                                "id": next(self._ids),
                                "type": "unsubscribe_events",
                                "subscription": sub_id,
                            }
                        )
                    )

    async def _switch(
        self,
        entity_ids: list[str],
        state: str,
        events: asyncio.Queue[dict[str, Any] | None],
    ) -> SwitchResult:
        current = await self._states(events)
        already = {e for e in entity_ids if current.get(e) == state}
        pending = {
            e
            for e in entity_ids
            if e not in already and current.get(e) != "unavailable"
        }
        changed: set[str] = set()

        def apply(event: dict[str, Any] | None) -> None:
            if event is None:
                raise HAUnreachableError("lost the connection while switching")
            entity_id, new = event["entity_id"], event.get("new_state")
            if entity_id in pending and new:
                if new["state"] == state:
                    changed.add(entity_id)
                if new["state"] in (state, "unavailable"):
                    pending.discard(entity_id)

        if pending:
            call = {
                "type": "call_service",
                "domain": "light",
                "service": f"turn_{state}",
                "target": {"entity_id": [e for e in entity_ids if e in pending]},
            }
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(self._switch_timeout_s):
                    # Refused: some lights may still have switched, so keep watching.
                    with contextlib.suppress(_RefusedError):
                        # No time limit of its own: switch_timeout_s bounds it, and
                        # Home Assistant answers only once the lights have tried.
                        await self._command(call, limited=False)
                    while pending:
                        apply(await events.get())
            # What arrived while the call was still running.
            while not events.empty():
                apply(events.get_nowait())
        return SwitchResult(
            changed=tuple(e for e in entity_ids if e in changed),
            already=tuple(e for e in entity_ids if e in already),
            unresponsive=tuple(
                e for e in entity_ids if e not in changed and e not in already
            ),
        )

    async def _states(
        self, events: asyncio.Queue[dict[str, Any] | None]
    ) -> dict[str, str]:
        """Each entity's state now; drops the changes already queued in `events`."""
        states = await self._command({"type": "get_states"})
        # Changes read before the answer are in it already; left queued, an old
        # one would count as the light's answer to the call. A lost connection
        # dropped here still fails the call: _ws is None by then.
        # shortcut: also drops changes read in the instant after the answer, before
        # this resumes; mark the queue in _read if that window ever matters.
        while not events.empty():
            events.get_nowait()
        return {s["entity_id"]: s["state"] for s in states}

    async def _keep_connected(self) -> None:
        while True:
            try:
                await self._session()
            except Exception:
                logger.warning("Home Assistant connection lost", exc_info=True)
            self._lost()
            await asyncio.sleep(self._reconnect_delay_s)

    def _lost(self) -> None:
        """Tell everyone waiting on the connection that it is gone."""
        self._ws = None
        for future in self._pending.values():
            if not future.done():
                future.set_exception(HAUnreachableError("connection lost"))
        for events in self._watchers.values():
            events.put_nowait(None)
        self._first_attempt.set()

    async def _session(self) -> None:
        # No proxy: the token goes to Home Assistant directly.
        async with websockets.connect(
            self._url,
            proxy=None,
            open_timeout=self.connect_timeout_s,
            max_size=2**26,  # get_states of a whole house is over the 1 MiB default
            close_timeout=0.1,
        ) as ws:
            async with asyncio.timeout(self.connect_timeout_s):
                await ws.recv()  # auth_required
                await ws.send(json.dumps({"type": "auth", "access_token": self._token}))
                if json.loads(await ws.recv())["type"] != "auth_ok":
                    raise HAUnreachableError("Home Assistant refused the token")
            self._ws = ws
            async with asyncio.TaskGroup() as group:
                group.create_task(self._read(ws))
                group.create_task(self._keep_registry_fresh())

    async def _read(self, ws: ClientConnection) -> None:
        async for raw in ws:
            message = json.loads(raw)
            if message["type"] == "result":
                future = self._pending.get(message["id"])
                if future and not future.done():
                    future.set_result(message)
            elif message["type"] == "event":
                self._on_event(message["id"], message["event"])
        raise HAUnreachableError("Home Assistant closed the connection")

    def _on_event(self, sub_id: int, event: dict[str, Any]) -> None:
        if event["event_type"] in _REGISTRY_EVENTS:
            self._registry_changed.set()
        elif event["event_type"] == "state_changed" and sub_id in self._watchers:
            self._watchers[sub_id].put_nowait(event["data"])

    async def _keep_registry_fresh(self) -> None:
        for event_type in _REGISTRY_EVENTS:
            await self._command({"type": "subscribe_events", "event_type": event_type})
        await self._read_registry()
        self._first_attempt.set()
        while True:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    self._registry_changed.wait(), self._refresh_interval_s
                )
            self._registry_changed.clear()
            await self._read_registry()

    async def _read_registry(self) -> None:
        areas, entities, devices, states = await asyncio.gather(
            self._command({"type": "config/area_registry/list"}),
            self._command({"type": "config/entity_registry/list"}),
            self._command({"type": "config/device_registry/list"}),
            self._command({"type": "get_states"}),
        )
        device_area = {d["id"]: d["area_id"] for d in devices}
        # Lights defined in YAML have no registry entry: they are in no area.
        registered = {e["entity_id"] for e in entities}
        yaml_lights = tuple(
            Light(s["entity_id"], None)
            for s in states
            if s["entity_id"].startswith("light.") and s["entity_id"] not in registered
        )
        self._registry = Registry(
            areas=tuple(
                Area(a["area_id"], a["name"], tuple(a.get("aliases", ())))
                for a in areas
            ),
            lights=tuple(
                Light(
                    e["entity_id"],
                    e.get("area_id") or device_area.get(e.get("device_id")),
                )
                for e in entities
                if e["entity_id"].startswith("light.") and not e.get("disabled_by")
            )
            + yaml_lights,
        )
        self._registry_read = True

    # ruff: disable[ANN401]  (the JSON Home Assistant answers with)
    async def _command(
        self,
        payload: dict[str, Any],
        *,
        msg_id: int | None = None,
        limited: bool = True,
    ) -> Any:
        """Send a command and return its result; HAUnreachableError when it cannot be done.

        Waits `command_timeout_s` for the answer, or without limit when not `limited`.
        """
        ws = self._ws
        if ws is None:
            raise HAUnreachableError("not connected to Home Assistant")
        msg_id = msg_id or next(self._ids)
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending[msg_id] = future
        try:
            await ws.send(json.dumps({"id": msg_id, **payload}))
            async with asyncio.timeout(self.command_timeout_s if limited else None):
                reply = await future
        except (websockets.ConnectionClosed, TimeoutError) as error:
            raise HAUnreachableError(f"no answer to {payload['type']}") from error
        finally:
            del self._pending[msg_id]
        if not reply["success"]:
            raise _RefusedError(f"Home Assistant refused {payload['type']}: {reply}")
        return reply.get("result")

    # ruff: enable[ANN401]
