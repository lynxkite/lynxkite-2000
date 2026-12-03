"""The FastAPI server for serving the LynxKite application."""

import asyncio
import io
import os
import pathlib
import shutil
import tempfile
import typing

import fastapi
import joblib
import pydantic
import starlette.background
import starlette.datastructures
import starlette.exceptions
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from lynxkite_core import folder_settings, opcontext, ops, workspace, workspace_paths
from pydantic_core import from_json

from . import acl, auth, crdt, workspace_export
from .terminal_emulator import capture_output, enable_thread_proxies
from .tqdm_emulator import ProgressReporter, capture_tqdm

try:
    import lynxkite_assistant

    assistant_router: fastapi.APIRouter | None = lynxkite_assistant.router
except ImportError:
    assistant_router = None

try:
    import lynxkite_enterprise.backend as enterprise_backend  # ty: ignore[unresolved-import]
except ImportError:
    enterprise_backend = None

try:
    from lynxkite_enterprise.lim_worker import register_lim_routes  # ty: ignore[unresolved-import]
except ImportError:
    register_lim_routes = None

LIM_WORKER = os.environ.get("AM_I_A_LIM_WORKER")
data_path = pathlib.Path()
acl.set_data_root(data_path)

mem = joblib.Memory(".joblib-cache", verbose=0)
ops.CACHE_WRAPPER = mem.cache

enable_thread_proxies()
opcontext.TERMINAL_EMULATOR = capture_output
opcontext.PROGRESS_REPORTER = ProgressReporter
opcontext.TQDM_CAPTURER = capture_tqdm
lynxkite_plugins = ops.detect_plugins()
ops.save_catalogs("plugins loaded")


async def _assistant_permission(request: fastapi.Request):
    """The assistant only reads the workspace in Ask mode. In Agent mode it edits the workspace."""
    body = await request.json()
    if not isinstance(body, dict):
        raise fastapi.HTTPException(status_code=400, detail="Invalid request")
    workspace_path = body.get("workspace")
    if not isinstance(workspace_path, str):
        raise fastapi.HTTPException(status_code=400, detail="Invalid workspace")
    safely_inside(data_path, workspace_path)
    action: acl.Action = "read" if body.get("mode") == "ask" else "write"
    await auth.check_permission(request, action, workspace_path)


app = fastapi.FastAPI(lifespan=crdt.lifespan)
app.include_router(crdt.router)
if assistant_router is not None:
    app.include_router(assistant_router, dependencies=[fastapi.Depends(_assistant_permission)])
if enterprise_backend is not None:
    enterprise_backend.register_routes(app, crdt)
if register_lim_routes is not None and LIM_WORKER:
    register_lim_routes(app)


class DownloadAwareGZipMiddleware(GZipMiddleware):
    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] in {
            "/api/download",
            "/api/export_workspace",
        }:
            # Avoid using GZip compression for download and export endpoints to monitor file sizes
            # note: this will make single file transfers uncompressed
            await self.app(scope, receive, send)
            return
        await super().__call__(scope, receive, send)


app.add_middleware(DownloadAwareGZipMiddleware)  # ty: ignore[invalid-argument-type]


def _get_ops(env: str):
    catalog = ops.CATALOGS[env]
    res = {op.name: op for op in catalog.values()}
    res.setdefault("Comment", ops.COMMENT_OP)
    return res


@app.get("/api/catalog")
async def get_catalog(workspace: str, request: fastapi.Request) -> dict[str, dict[str, ops.Op]]:
    await auth.check_permission(request, "read", workspace)
    ops.load_user_scripts(workspace)
    return {env: _get_ops(env) for env in ops.CATALOGS}


@app.get("/api/config")
def get_config() -> dict[str, bool | str | None]:
    return {
        "assistant_available": assistant_router is not None,
        "authentication_issuer": auth.issuer,
        "authentication_audience": auth.audience,
        "enterprise_available": enterprise_backend is not None,
    }


@app.get("/api/permissions")
async def get_permissions(path: str, request: fastapi.Request) -> dict[str, bool]:
    return await auth.effective_permissions(request, path)


@app.get("/api/permissions/me")
async def get_permissions_me(request: fastapi.Request) -> dict[str, bool]:
    return await auth.effective_permissions(request, "")


@app.post("/api/delete")
async def delete_workspace(req: dict, request: fastapi.Request):
    await auth.check_permission(request, "write", req["path"])
    assert isinstance(req["path"], str)
    workspace_path: pathlib.Path = safely_inside(data_path, req["path"])
    crdt_path: pathlib.Path = safely_inside(data_path / ".crdt", f"{req['path']}.crdt")
    if workspace_paths.is_workspace_bundle(workspace_path):
        shutil.rmtree(workspace_path)
    else:
        workspace_path.unlink()
    crdt_path.unlink(missing_ok=True)
    crdt.delete_room(req["path"])


@app.get("/api/node_output")
async def get_node_output(workspace: str, node_id: str, version: int, request: fastapi.Request):
    await auth.check_permission(request, "read", workspace)
    if not workspace_paths.is_workspace_bundle(workspace):
        raise fastapi.HTTPException(status_code=404, detail="Output not found")
    json_path = safely_inside(
        data_path, data_path / workspace_paths.display_path(workspace, node_id)
    )
    output = None
    if json_path.exists():
        with open(json_path, mode="r") as f:
            output = from_json(f.read())
    if output is None:
        raise fastapi.HTTPException(status_code=404, detail="Output not found")
    return output


class DirectoryEntry(pydantic.BaseModel):
    name: str
    type: str


def _get_path_type(path: pathlib.Path) -> str:
    if path.is_dir() and workspace_paths.is_workspace_bundle(path):
        return "workspace"
    elif path.is_dir():
        return "directory"
    else:
        return "file"


@app.get("/api/dir/list")
async def list_dir(path: str, request: fastapi.Request):
    await auth.check_permission(request, "read", path)
    user = await auth.get_current_user(request)
    dir_path = safely_inside(data_path, path)
    auth_on = auth.is_auth_enabled()
    entries: list[DirectoryEntry] = []
    for p in dir_path.iterdir():
        if p.name.startswith(".") or p.name == folder_settings.SETTINGS_FILENAME:
            continue
        rel = p.relative_to(data_path).as_posix()
        if auth_on and not acl.has_permission(user, "read", rel):
            continue
        entries.append(DirectoryEntry(name=rel, type=_get_path_type(p)))
    return sorted(entries, key=lambda x: (x.type != "directory", x.name.lower()))


SEARCH_LIMIT = 20


def _search_paths(query: str, user, auth_on: bool, limit: int) -> list[DirectoryEntry]:
    matches = []
    for root, dirs, files in os.walk(data_path):
        # Hidden and "__" entries are not shown in the directory browser either.
        dirs[:] = [d for d in dirs if not d.startswith((".", "__"))]
        for name in dirs + files:
            if name.startswith((".", "__")) or name == folder_settings.SETTINGS_FILENAME:
                continue
            p = pathlib.Path(root) / name
            rel = p.relative_to(data_path).as_posix()
            if query not in rel.lower():
                continue
            if auth_on and not acl.has_permission(user, "read", rel):
                continue
            matches.append(DirectoryEntry(name=rel, type=_get_path_type(p)))
    matches.sort(key=lambda x: (x.type != "directory", x.name.lower()))
    return matches[:limit]


@app.get("/api/dir/search")
async def search_dir(q: str, request: fastapi.Request, limit: int = SEARCH_LIMIT):
    """Finds files and folders whose path contains `q`, ignoring case."""
    user = await auth.get_current_user(request)
    auth_on = auth.is_auth_enabled()
    query = q.strip().lower()
    if not query:
        return []
    # Walking the data directory can take a while. Do it off the event loop.
    return await asyncio.to_thread(_search_paths, query, user, auth_on, limit)


@app.get("/api/dir/get_local_settings")
async def get_dir_settings(path: str, request: fastapi.Request):
    await auth.check_permission(request, "read", path)
    safely_inside(data_path, path)
    settings = folder_settings.get_local_settings(data_path, path)
    return settings


@app.post("/api/dir/set_local_settings")
async def set_local_settings(req: dict, request: fastapi.Request):
    await auth.check_permission(request, "write", req["path"])
    safely_inside(data_path, req["path"])
    new_settings = folder_settings.FolderSettings.model_validate(req["settings"])
    folder_settings.set_local_settings(data_path, req["path"], new_settings)
    return {"status": "ok"}


@app.get("/api/get_settings_schema")
async def get_settings_schema(request: fastapi.Request):
    await auth.check_permission(request, "read", "")
    schema = folder_settings.get_settings_schema()
    return schema


@app.post("/api/dir/mkdir")
async def make_dir(req: dict, request: fastapi.Request):
    await auth.check_permission(request, "write", req["path"])
    path = safely_inside(data_path, req["path"])
    assert not path.exists(), f"{path} already exists"
    path.mkdir()


@app.post("/api/dir/delete")
async def delete_dir(req: dict, request: fastapi.Request):
    await auth.check_permission(request, "write", req["path"])
    path: pathlib.Path = safely_inside(data_path, req["path"])
    assert all([path.exists(), path.is_dir()]), f"Path '{path}' is invalid"
    shutil.rmtree(path)


@app.post("/api/rename")
async def rename_path(req: dict, request: fastapi.Request):
    await auth.check_permission(request, "write", req["old_path"])
    await auth.check_permission(request, "write", req["new_path"])
    old_path: pathlib.Path = safely_inside(data_path, req["old_path"])
    new_path: pathlib.Path = safely_inside(data_path, req["new_path"])
    assert old_path.exists(), f"Path '{old_path}' does not exist"
    assert not new_path.exists(), f"Path '{new_path}' already exists"
    old_rel = req["old_path"]
    old_path.rename(new_path)
    # Drop any open room under the old name so clients don't keep stale pointers.
    crdt.delete_room(old_rel)
    (data_path / ".crdt" / f"{old_rel}.crdt").unlink(missing_ok=True)


@app.get("/api/service/{module_path:path}")
async def service_get(req: fastapi.Request, module_path: str):
    """Executors can provide extra HTTP APIs through the /api/service endpoint."""
    await auth.check_permission(req, "read", "")
    module = lynxkite_plugins[module_path.split("/")[0]]
    return await module.api_service_get(req)


@app.post("/api/service/{module_path:path}")
async def service_post(req: fastapi.Request, module_path: str):
    """Executors can provide extra HTTP APIs through the /api/service endpoint."""
    await auth.check_permission(req, "write", "")
    module = lynxkite_plugins[module_path.split("/")[0]]
    return await module.api_service_post(req)


def safely_inside(base: pathlib.Path, relative: str | pathlib.Path) -> pathlib.Path:
    path = base / relative
    path_r = path.resolve()
    base_r = base.resolve()
    if not path_r.is_relative_to(base_r):
        raise fastapi.HTTPException(status_code=400, detail=f"Path '{path}' is invalid")
    return path


@app.post("/api/upload")
async def upload(req: fastapi.Request, dir: str = "uploads") -> dict[str, str]:
    """Receives file uploads and stores them in DATA_PATH/dir."""
    await auth.check_permission(req, "write", dir)
    upload_dir = safely_inside(data_path, dir)
    form = await req.form()
    for name, file in form.multi_items():
        if (
            name == "file"
            and isinstance(file, starlette.datastructures.UploadFile)
            and file.filename
        ):
            file_path = safely_inside(upload_dir, file.filename)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            with file_path.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
        elif name == "directory" and isinstance(file, str):
            file_path = safely_inside(upload_dir, file)
            file_path.mkdir(parents=True, exist_ok=True)
    return {"status": "ok"}


@app.post("/api/download")
async def download(req: dict, request: fastapi.Request):
    """Sends a file from DATA_PATH to the client."""
    await auth.check_permission(request, "read", req["path"])
    file_path = safely_inside(data_path, req["path"])
    if not file_path.exists():
        raise fastapi.HTTPException(status_code=404, detail="File not found")
    if file_path.is_dir():
        zip_path = pathlib.Path(
            shutil.make_archive(file_path.stem, "zip", file_path.parent, file_path.name)
        )
        return fastapi.responses.FileResponse(
            zip_path,
            filename=zip_path.name,
            background=starlette.background.BackgroundTask(zip_path.unlink),
        )

    return fastapi.responses.FileResponse(file_path)


@app.post("/api/export_workspace")
async def export_workspace(req: dict, request: fastapi.Request):
    """Sends a static workspace ZIP to the client."""
    await auth.check_permission(request, "read", req["path"])
    workspace_path = pathlib.Path(req["path"])
    file_path = safely_inside(data_path, req["path"])
    if (
        not file_path.exists()
        or not file_path.is_dir()
        or not workspace_paths.is_workspace_bundle(file_path)
    ):
        raise fastapi.HTTPException(status_code=404, detail="Workspace not found")
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as f:
        zip_path = pathlib.Path(f.name)
    workspace_export.build_workspace_zip(
        zip_path,
        data_path,
        workspace_path,
        pathlib.Path(__file__).parent / "web_assets",
    )
    return fastapi.responses.FileResponse(
        zip_path,
        filename=f"{workspace_path.stem}.zip",
        background=starlette.background.BackgroundTask(zip_path.unlink),
    )


@app.post("/api/execute_workspace")
async def execute_workspace(name: str, req: fastapi.Request):
    """Trigger and await the execution of a workspace."""
    await auth.check_permission(req, "write", name)
    if not workspace_paths.is_workspace_bundle(name):
        raise fastapi.HTTPException(status_code=404, detail="Workspace not found")
    room = await crdt.get_room(name)
    ws_pyd = workspace.Workspace.model_validate(room.ws.to_py())
    await crdt.execute(name, room.ws, ws_pyd)


class ExportTableRequest(pydantic.BaseModel):
    workspace_name: str
    box_id: str
    output_id: str
    table_name: str
    format: str


@app.post("/api/export_table")
async def export_table(
    export_req: ExportTableRequest,
    req: fastapi.Request,
):
    """Export a table output as a downloadable file."""
    workspace_name = export_req.workspace_name
    box_id = export_req.box_id
    output_id = export_req.output_id
    table_name = export_req.table_name
    format = export_req.format
    # While we are _reading_ the table, we need to execute the workspace to access it.
    await auth.check_permission(req, "write", workspace_name)
    room = await crdt.get_room(workspace_name)
    ws_pyd = workspace.Workspace.model_validate(room.ws.to_py())
    result = await crdt.execute(workspace_name, room.ws, ws_pyd)
    t = type(result)
    if f"{t.__module__}.{t.__name__}" == "lynxkite_graph_analytics.core.WorkspaceResult":
        # This is specific to lynxkite_graph_analytics.
        import lynxkite_graph_analytics.core

        result = typing.cast(lynxkite_graph_analytics.core.WorkspaceResult, result)
        output = result.outputs[box_id, output_id]
        df = output.dfs[table_name]
        if format == "csv":
            return fastapi.responses.StreamingResponse(
                io.StringIO(df.to_csv(index=False)),
                media_type="text/csv",
                headers={"Content-Disposition": f"attachment; filename={table_name}.csv"},
            )
        elif format == "parquet":
            return fastapi.responses.StreamingResponse(
                io.BytesIO(df.to_parquet(index=False)),
                media_type="application/octet-stream",
                headers={"Content-Disposition": f"attachment; filename={table_name}.parquet"},
            )
        else:
            raise fastapi.HTTPException(status_code=400, detail="Unsupported format")


class SPAStaticFiles(StaticFiles):
    """Route everything to index.html. https://stackoverflow.com/a/73552966/3318517"""

    async def get_response(self, path: str, scope):
        try:
            return await super().get_response(path, scope)
        except (
            fastapi.HTTPException,
            starlette.exceptions.HTTPException,
        ) as ex:
            if ex.status_code == 404:
                return await super().get_response(".", scope)
            else:
                raise ex


static_dir = SPAStaticFiles(packages=[("lynxkite_app", "web_assets")], html=True)
app.mount("/", static_dir, name="web_assets")
