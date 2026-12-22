# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Scene tools for the built-in Blender integration on a hosted Studio."""

from __future__ import annotations

import json
import os
import socket
import time
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from integrations.blender.runtime import runtime_path
from integrations.editor_preview.thread_scope import thread_scope
from state.tool_policy import get_tool_policy
from utils.account_context import current_account
from utils.host_policy import loopback_bind_active, tunnel_connector_active

ADDRESS = "builtin:hosted-blender"
BRIDGE_PORT = 9876
MAX_RESPONSE_BYTES = 256 * 1024

Name = Annotated[str, Field(min_length = 1, max_length = 63, pattern = r"^[^\x00-\x1f\x7f]+$")]
Coordinate = Annotated[FiniteFloat, Field(ge = -1000, le = 1000)]
Size = Annotated[FiniteFloat, Field(ge = 0.001, le = 1000)]
Angle = Annotated[FiniteFloat, Field(ge = -360, le = 360)]
Color = Annotated[str, Field(pattern = r"^#[a-fA-F0-9]{6}$")]

# A homogeneous array advertises each coordinate constraint once in the MCP catalog.
Location = Annotated[list[Coordinate], Field(min_length = 3, max_length = 3)]
Scale = Annotated[list[Size], Field(min_length = 3, max_length = 3)]
Rotation = Annotated[list[Angle], Field(min_length = 3, max_length = 3)]


class ToolInput(BaseModel):
    model_config = ConfigDict(extra = "forbid")


class SceneInput(ToolInput):
    pass


class Mesh(ToolInput):
    name: Name
    kind: Literal["cube", "sphere", "ico_sphere", "cylinder", "cone", "torus"]
    location: Location
    scale: Scale = [1, 1, 1]
    rotation_degrees: Rotation = [0, 0, 0]
    color: Color = "#68B6A5"


class MeshEdit(ToolInput):
    name: Name
    location: Optional[Location] = None
    scale: Optional[Scale] = None
    rotation_degrees: Optional[Rotation] = None
    color: Optional[Color] = None


class AddInput(ToolInput):
    meshes: list[Mesh] = Field(min_length = 1, max_length = 16)


class EditInput(ToolInput):
    meshes: list[MeshEdit] = Field(min_length = 1, max_length = 16)


def configured() -> bool:
    return (
        os.environ.get("UNSLOTH_STUDIO_HOSTED_BLENDER_MCP") == "1"
        and loopback_bind_active()
        and tunnel_connector_active()
    )


def authorized() -> bool:
    account = current_account()
    return (
        configured()
        and get_tool_policy() is not False
        and account.is_owner
        and account.credential_gen is not None
        and not account.via_api_key
    )


def is_server(server: dict) -> bool:
    return server.get("builtin_id") == "blender" and server.get("url") == ADDRESS


def _summary_source() -> str:
    # Use Blender Lab's pinned scene inspection code from the verified MCP runtime.
    source = runtime_path() / "blmcp" / "tools" / "get_objects_summary_toolcode.py"
    return source.read_text(encoding = "utf-8") + "\nresult = main(None)._asdict()\n"


_COLOR = """
def set_color(obj, color):
    rgb = tuple(int(color[i:i+2], 16) / 255 for i in (1, 3, 5))
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    material = bpy.data.materials.new(obj.name + " Color")
    material.diffuse_color = (*rgb, 1.0)
    material.use_nodes = True
    material.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (*rgb, 1.0)
    obj.data.materials.clear()
    obj.data.materials.append(material)
"""

_ADD = (
    """
import bpy
import math
"""
    + _COLOR
    + """
if bpy.context.mode != "OBJECT":
    raise ValueError("Switch Blender to Object Mode before adding meshes.")
names = [entry["name"] for entry in meshes]
if len(set(names)) != len(names) or any(bpy.context.scene.objects.get(name) for name in names):
    raise ValueError("Each new mesh needs a distinct unused name.")
constructors = {
    "cube": bpy.ops.mesh.primitive_cube_add,
    "sphere": bpy.ops.mesh.primitive_uv_sphere_add,
    "ico_sphere": bpy.ops.mesh.primitive_ico_sphere_add,
    "cylinder": bpy.ops.mesh.primitive_cylinder_add,
    "cone": bpy.ops.mesh.primitive_cone_add,
    "torus": bpy.ops.mesh.primitive_torus_add,
}
created = []
for entry in meshes:
    constructors[entry["kind"]](location=entry["location"])
    obj = bpy.context.object
    obj.name = entry["name"]
    obj.scale = entry["scale"]
    obj.rotation_euler = tuple(math.radians(angle) for angle in entry["rotation_degrees"])
    set_color(obj, entry["color"])
    created.append(obj.name)
bpy.ops.object.select_all(action="DESELECT")
result = {"scene": bpy.context.scene.name, "created": created}
"""
)

_EDIT = (
    """
import bpy
import math
"""
    + _COLOR
    + """
targets = [(entry, bpy.context.scene.objects.get(entry["name"])) for entry in meshes]
if any(not obj or obj.type != "MESH" or obj.library for _, obj in targets):
    raise ValueError("Each name must identify an editable mesh in the open scene.")
for entry, obj in targets:
    if entry["location"] is not None:
        obj.location = entry["location"]
    if entry["scale"] is not None:
        obj.scale = entry["scale"]
    if entry["rotation_degrees"] is not None:
        obj.rotation_euler = tuple(math.radians(angle) for angle in entry["rotation_degrees"])
    if entry["color"] is not None:
        set_color(obj, entry["color"])
result = {"scene": bpy.context.scene.name, "updated": [obj.name for _, obj in targets]}
"""
)

_TOOLS = {
    "get_objects_summary": (SceneInput, "Inspect the open Blender scene and its objects."),
    "add_meshes": (
        AddInput,
        "Create native Blender mesh primitives with names, positions, scale and hex colors.",
    ),
    "update_meshes": (
        EditInput,
        "Move, rotate, resize or recolor named meshes in the open Blender scene.",
    ),
}


def tools() -> list[dict]:
    return [
        {"name": name, "description": description, "inputSchema": model.model_json_schema()}
        for name, (model, description) in _TOOLS.items()
    ]


def _execute(
    source: str,
    timeout: Optional[float],
    cancel_event = None,
) -> dict:
    limit = min(timeout, 15) if timeout is not None else 15
    if limit <= 0 or (cancel_event is not None and cancel_event.is_set()):
        raise TimeoutError()
    deadline = time.monotonic() + limit
    request = json.dumps({"type": "execute", "code": source, "strict_json": True}).encode()
    with socket.create_connection(("127.0.0.1", BRIDGE_PORT), timeout = limit) as connection:
        connection.sendall(request + b"\0")
        data = bytearray()
        while len(data) <= MAX_RESPONSE_BYTES:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or (cancel_event is not None and cancel_event.is_set()):
                raise TimeoutError()
            connection.settimeout(remaining)
            chunk = connection.recv(8192)
            if not chunk:
                break
            data.extend(chunk)
            if b"\0" in chunk:
                break
    response, delimiter, _ = data.partition(b"\0")
    if not delimiter or len(response) > MAX_RESPONSE_BYTES:
        raise ValueError("Invalid Blender bridge response")
    payload = json.loads(response)
    if not isinstance(payload, dict):
        raise ValueError("Invalid Blender bridge response")
    return payload


def call(
    tool: str,
    arguments: dict,
    *,
    timeout: Optional[float],
    cancel_event = None,
    thread_id: str | None = None,
) -> str:
    if not authorized():
        return "Error: Hosted Blender tools require the signed-in Studio owner."
    if not thread_id:
        return "Error: Open a Studio chat before using its Blender scene."
    spec = _TOOLS.get(tool)
    if spec is None:
        return "Error: This tool is unavailable in hosted Blender."
    try:
        data = spec[0].model_validate(arguments)
    except ValidationError as exc:
        return "Error: " + "; ".join(
            f"{'.'.join(map(str, issue['loc']))}: {issue['msg']}" for issue in exc.errors()
        )
    try:
        if tool == "get_objects_summary":
            source = _summary_source()
        else:
            source = "meshes = " + repr(data.model_dump()["meshes"]) + "\n"
            source += _ADD if tool == "add_meshes" else _EDIT
        # The add-on runs on the same Blender main thread as this operation.
        source = (
            "import bpy\n"
            "bind_preview = bpy.app.driver_namespace.get('unsloth_preview_bind')\n"
            "if bind_preview is None:\n"
            "    result = {'unsloth_preview_unpaired': True}\n"
            "else:\n"
            f"    with bind_preview({thread_scope(thread_id)!r}, save={tool != 'get_objects_summary'}):\n"
            f"        exec({source!r}, globals())\n"
        )
        payload = _execute(source, timeout, cancel_event)
    except OSError:
        return "Error: The Blender bridge did not respond. Check the Blender add-on and Test connection."
    except ValueError:
        return "Error: The Blender bridge returned an invalid response."
    if payload.get("status") != "ok":
        return (
            "Error: "
            + str(payload.get("message") or "Blender could not complete the scene operation.")[:500]
        )
    result = payload.get("result")
    if result == {"unsloth_preview_unpaired": True}:
        return "Error: Pair the Unsloth preview add-on to use this chat's Blender scene."
    return json.dumps(result, ensure_ascii = False)
