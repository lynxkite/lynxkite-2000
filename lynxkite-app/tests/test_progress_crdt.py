import json
from types import SimpleNamespace

import pycrdt
import pytest
from lynxkite_app import progress_crdt


class FakeRoom:
    def __init__(self):
        doc = pycrdt.Doc()
        doc["workspace"] = self.ws = pycrdt.Map({"nodes": pycrdt.Array(), "edges": pycrdt.Array()})


class FakeServer:
    def __init__(self, *room_names):
        self.rooms = {name: FakeRoom() for name in room_names}


@pytest.fixture
def progress_doc(monkeypatch):
    doc = pycrdt.Doc()
    doc["workspaces"] = pycrdt.Map()
    monkeypatch.setattr(progress_crdt, "_progress_ydoc", doc)
    monkeypatch.setattr(progress_crdt, "_active_workspace_ws_connections", {})
    monkeypatch.setattr(progress_crdt, "_run_started_at", {})
    monkeypatch.setattr(progress_crdt, "_run_started_by", {})
    return doc["workspaces"]


def _entry(ws_map, room_name):
    return json.loads(ws_map[room_name])


def test_progress_shows_who_started_the_run(progress_doc):
    room = "a.lynxkite"
    server = FakeServer(room)
    progress_crdt.on_workspace_connection_open(room, server)
    assert _entry(progress_doc, room)["user"] is None
    progress_crdt.mark_run_started(room, "Alice")
    progress_crdt.update_progress_workspaces(server)
    assert _entry(progress_doc, room)["user"] == "Alice"
    # Opening the workspace does not make you look responsible for the run.
    progress_crdt.on_workspace_connection_open(room, server)
    assert _entry(progress_doc, room)["user"] == "Alice"
    # Finished runs still show who started them.
    progress_crdt.mark_run_finished(room)
    progress_crdt.update_progress_workspaces(server)
    assert _entry(progress_doc, room)["user"] == "Alice"
    progress_crdt.mark_run_started(room, None)
    progress_crdt.update_progress_workspaces(server)
    assert _entry(progress_doc, room)["user"] is None
    progress_crdt.delete_workspace_entry(room)
    assert room not in progress_doc


def test_running_workspace_is_listed_when_nobody_has_it_open(progress_doc):
    room = "a.lynxkite"
    server = FakeServer(room)
    progress_crdt.on_workspace_connection_open(room, server)
    progress_crdt.mark_run_started(room, "Alice")
    progress_crdt.on_workspace_connection_close(room, server)
    assert _entry(progress_doc, room)["user"] == "Alice"
    progress_crdt.mark_run_finished(room)
    progress_crdt.update_progress_workspaces(server)
    assert room not in progress_doc


def test_workspace_room_only_lists_its_workspace(progress_doc, monkeypatch):
    scoped = pycrdt.Doc()
    scoped["workspaces"] = pycrdt.Map()
    progress_server = SimpleNamespace(
        rooms={
            progress_crdt.PROGRESS_ROOM: SimpleNamespace(ydoc=pycrdt.Doc()),
            "a.lynxkite": SimpleNamespace(ydoc=scoped),
        }
    )
    monkeypatch.setattr(progress_crdt, "_progress_server", progress_server)
    server = FakeServer("a.lynxkite", "b.lynxkite")
    progress_crdt.mark_run_started("a.lynxkite", "Alice")
    progress_crdt.on_workspace_connection_open("a.lynxkite", server)
    progress_crdt.on_workspace_connection_open("b.lynxkite", server)
    assert set(progress_doc.keys()) == {"a.lynxkite", "b.lynxkite"}
    assert set(scoped["workspaces"].keys()) == {"a.lynxkite"}
    assert _entry(scoped["workspaces"], "a.lynxkite")["user"] == "Alice"
    progress_crdt.mark_run_finished("a.lynxkite")
    progress_crdt.on_workspace_connection_close("a.lynxkite", server)
    assert "a.lynxkite" not in scoped["workspaces"]
