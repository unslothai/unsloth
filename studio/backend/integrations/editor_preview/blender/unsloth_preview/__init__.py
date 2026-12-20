# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

bl_info = {
    "name": "Unsloth Studio Live Preview",
    "author": "Unsloth",
    "version": (0, 1, 0),
    "blender": (4, 3, 0),
    "location": "3D View > Sidebar > Unsloth",
    "category": "3D View",
}

import json
import math
import os
import re
import secrets
import struct
import threading
import time
import zlib
from contextlib import closing, contextmanager
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from queue import Empty, Full, Queue
from urllib.parse import urlsplit

import bpy
import gpu
from bpy.props import StringProperty
from mathutils import Quaternion, Vector

PERIOD = 1 / 60
IDLE_PERIOD = 0.16
INPUT_PERIOD = 1 / 120
IDLE_REDRAW_PERIOD = 0.125
INTERACTIVE_SECONDS = 0.25
BIND_PREVIEW = "unsloth_preview_bind"
CHAT_SCENE = "unsloth_chat_scope"
bridge = None
target = None
handle = None
offscreen = None
drawing = False
next_capture = 0.0
readback = None


class AdapterResponseError(Exception):
    def __init__(self, code):
        self.code = code


def png(width, height, rgba):
    rgb = bytearray(width * height * 3)
    for channel in range(3):
        rgb[channel::3] = rgba[channel::4]
    stride = width * 3
    lines = b"".join(b"\0" + rgb[i : i + stride] for i in range(len(rgb) - stride, -1, -stride))

    def chunk(kind, payload):
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(lines, 1))
        + chunk(b"IEND", b"")
    )


def latest(queue, value):
    try:
        queue.get_nowait()
    except Empty:
        pass
    try:
        queue.put_nowait(value)
    except Full:
        pass


class Bridge:
    def __init__(
        self,
        pairing,
        scene_directory = None,
    ):
        endpoint, token = pairing.split()
        if not re.fullmatch(
            r"http://(?:127\.0\.0\.1|\[::1\]):\d+/api/editor-preview/adapter/blender/[\w-]+",
            endpoint,
        ):
            raise ValueError("Paste the Blender pairing code from Unsloth Studio.")
        target_url = urlsplit(endpoint)
        self.path = target_url.path
        self.headers = {
            "Authorization": "Bearer " + token,
            "X-Unsloth-Preview-Instance": secrets.token_hex(16),
        }
        self.scope = ""
        self.scene = None
        self.binding = ""
        self.scene_directory = Path(scene_directory) if scene_directory else None
        self.http = HTTPConnection(target_url.hostname, target_url.port, timeout = 0.7)
        self.raw_exchange = False
        self.direct_readback = True
        self.raw_workers = []
        self.sequence = 0
        self.frames = Queue(maxsize = 1)
        self.gestures = Queue(maxsize = 8)
        self.stop = threading.Event()
        self.active = False
        self.interactive_until = 0.0
        self.idle_redraw_at = 0.0
        self.status = "Connecting"
        self.thread = threading.Thread(target = self.loop, daemon = True)
        self.thread.start()

    def bind(
        self,
        scope,
        scene = None,
    ):
        if (scope, scene) != (self.scope, self.scene):
            self.scope, self.scene = scope, scene
            self.binding = scope + "." + secrets.token_hex(16) if scope else ""
            self.active = False

    def scene_path(self, scope):
        if not re.fullmatch(r"[a-f0-9]{64}", scope):
            raise ValueError("Choose a chat before using Blender.")
        if self.scene_directory is None:
            self.scene_directory = Path(
                bpy.utils.user_resource(
                    "DATAFILES",
                    path = "unsloth-studio/scenes",
                    create = True,
                )
            )
        self.scene_directory.mkdir(mode = 0o700, parents = True, exist_ok = True)
        return self.scene_directory / (scope + ".blend")

    def chat_scene(self, scope):
        path = self.scene_path(scope)
        for scene in bpy.data.scenes:
            if scene.get(CHAT_SCENE) == scope:
                return scene
        if path.is_file():
            with bpy.data.libraries.load(str(path)) as (library, imported):
                if len(library.scenes) != 1:
                    raise ValueError("The chat project must contain one Blender scene.")
                imported.scenes = library.scenes
            scene = imported.scenes[0]
            if scene is None or scene.get(CHAT_SCENE) != scope:
                raise ValueError("The saved Blender scene belongs to another chat.")
            return scene
        scene = bpy.data.scenes.new("Chat " + scope[:8])
        scene[CHAT_SCENE] = scope
        scene.use_fake_user = True
        return scene

    def save_scene(self, scope, scene):
        path = self.scene_path(scope)
        temporary = path.with_name("." + path.stem + "-" + secrets.token_hex(8) + ".blend")
        try:
            bpy.data.libraries.write(
                str(temporary), {scene}, path_remap = "RELATIVE_ALL", fake_user = True, compress = True
            )
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok = True)

    def request(
        self,
        path,
        data = None,
        content_type = "image/png",
        *,
        binding,
        connection = None,
        sequence = None,
    ):
        headers = {**self.headers, "X-Unsloth-Preview-Binding": binding}
        if data is not None:
            headers["Content-Type"] = content_type
        if sequence is not None:
            headers["X-Unsloth-Frame-Sequence"] = str(sequence)
            headers["Content-Length"] = str(sum(map(len, data)))
        connection = connection or self.http
        connection.request("GET" if data is None else "POST", self.path + path, data, headers)
        response = connection.getresponse()
        body = response.read()
        if not 200 <= response.status < 300:
            raise AdapterResponseError(response.status)
        if path == "/input":
            self.raw_exchange = response.getheader("X-Unsloth-Frame-Format") == "rgba-exchange"
        return body

    def add_gesture(self, binding, gesture):
        if any(gesture.values()):
            try:
                self.gestures.put_nowait((binding, gesture))
            except Full:
                pass

    def upload_raw(self):
        with closing(HTTPConnection(self.http.host, self.http.port, timeout = 0.7)) as connection:
            while not self.stop.is_set():
                try:
                    binding, sequence, (width, height, pixels) = self.frames.get(timeout = 0.1)
                except Empty:
                    continue
                if not self.active or binding != self.binding:
                    continue
                try:
                    data = self.request(
                        "/exchange",
                        (struct.pack(">HH", width, height), pixels),
                        "application/x-unsloth-rgba",
                        binding = binding,
                        connection = connection,
                        sequence = sequence,
                    )
                    gesture = json.loads(data)
                    if gesture.pop("active") and binding == self.binding:
                        self.add_gesture(binding, gesture)
                except AdapterResponseError as error:
                    if error.code in (413, 415):
                        self.direct_readback = False
                except (OSError, HTTPException, ValueError):
                    connection.close()

    def loop(self):
        try:
            while not self.stop.is_set():
                try:
                    binding = self.binding
                    frame = None
                    if self.active and not self.raw_exchange:
                        try:
                            # Send a captured frame as soon as it is ready. The timeout
                            # keeps camera input moving between viewport draws.
                            frame_binding, _, pixels = self.frames.get(timeout = PERIOD)
                            if frame_binding == binding:
                                frame = pixels
                        except Empty:
                            pass
                    body = self.request("/input", binding = binding)
                    if binding != self.binding:
                        continue
                    gesture = json.loads(body)
                    self.active = gesture.pop("active")
                    self.status = "Live" if self.active else "Waiting for Studio"
                    if self.active:
                        self.add_gesture(binding, gesture)
                        if self.raw_exchange and not self.raw_workers:
                            self.raw_workers = [
                                threading.Thread(target = self.upload_raw, daemon = True)
                                for _ in range(2)
                            ]
                            for worker in self.raw_workers:
                                worker.start()
                        if self.raw_exchange:
                            self.stop.wait(PERIOD)
                        elif frame is not None:
                            self.request("/frame", png(*frame), binding = binding)
                except AdapterResponseError as error:
                    self.active = False
                    if error.code in (401, 409):
                        self.status = "Start a new preview in Studio"
                        return
                    self.status = "Waiting for Studio"
                    self.stop.wait(0.5)
                except (OSError, HTTPException, ValueError):
                    self.http.close()
                    self.active = False
                    self.status = "Waiting for Studio"
                    self.stop.wait(0.5)
                if not self.active:
                    self.stop.wait(IDLE_PERIOD)
        finally:
            self.http.close()
            self.stop.set()
            for worker in self.raw_workers:
                worker.join()


def free_buffer():
    global offscreen, readback
    readback = None
    if offscreen is not None:
        try:
            offscreen.free()
        except (ReferenceError, RuntimeError):
            pass
        offscreen = None


def read_pixels(framebuffer, x, y, width, height):
    global readback
    size = width * height * 4
    if readback is None or len(readback) != size:
        readback = gpu.types.Buffer("UBYTE", size)
    framebuffer.read_color(x, y, width, height, 4, 0, "UBYTE", data = readback)
    return bytes(readback)


def capture():
    global drawing, offscreen, next_capture
    context = bpy.context
    if (
        drawing
        or not bridge
        or not bridge.active
        or context.area is None
        or context.area.as_pointer() != target
    ):
        return
    if bridge.scope and context.scene.as_pointer() != bridge.scene:
        return
    now = time.monotonic()
    if now + 0.002 < next_capture:
        return
    region, view = context.region, context.region_data
    if not view or region.width < 1 or region.height < 1:
        return
    scale = min(1, 1280 / region.width, 720 / region.height)
    width, height = max(1, round(region.width * scale)), max(1, round(region.height * scale))
    drawing = True
    next_capture = max(now - 0.004, next_capture) + PERIOD
    try:
        bridge.sequence += 1
        framebuffer = gpu.state.active_framebuffer_get()
        x, y, source_width, source_height = framebuffer.viewport_get()
        if (
            (source_width, source_height) == (region.width, region.height)
            and (
                source_width <= 1536
                and source_height <= 1024
                and source_width * source_height * 4 + 4 <= 4 * 1024 * 1024
            )
            and bridge.raw_exchange
            and bridge.direct_readback
        ):
            pixels = read_pixels(framebuffer, x, y, source_width, source_height)
            latest(
                bridge.frames,
                (bridge.binding, bridge.sequence, (source_width, source_height, pixels)),
            )
        else:
            # Oversize or incompatible framebuffers need a bounded offscreen render.
            if offscreen is None or (width, height) != (offscreen.width, offscreen.height):
                free_buffer()
                offscreen = gpu.types.GPUOffScreen(width, height)
            offscreen.draw_view3d(
                context.scene,
                context.view_layer,
                context.space_data,
                region,
                view.view_matrix,
                view.window_matrix,
                do_color_management = True,
            )
            with offscreen.bind():
                pixels = read_pixels(gpu.state.active_framebuffer_get(), 0, 0, width, height)
            latest(bridge.frames, (bridge.binding, bridge.sequence, (width, height, pixels)))
    except (RuntimeError, ReferenceError):
        free_buffer()
    finally:
        drawing = False


def apply_gesture(view, gesture):
    rotation = view.view_rotation.copy()
    right = rotation @ Vector((1, 0, 0))
    up = rotation @ Vector((0, 1, 0))
    yaw = Quaternion((0, 0, 1), -gesture["orbit_x"] * math.pi)
    pitch = Quaternion(right, -gesture["orbit_y"] * math.pi)
    view.view_rotation = (yaw @ pitch @ rotation).normalized()
    distance = view.view_distance
    view.view_location += (up * gesture["pan_y"] - right * gesture["pan_x"]) * distance * 2
    view.view_distance = max(0.01, min(10000, distance * math.exp(gesture["zoom"] * 1.7)))


def find_target():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D" and area.as_pointer() == target:
                return window, area
    return None, None


@contextmanager
def bind_model_view(scope, *, save = True):
    window, area = find_target()
    if area is None:
        bridge.bind("")
        raise RuntimeError("Pair a Blender viewport before using this chat's scene.")
    scene = bridge.chat_scene(scope)
    switching = bridge.scope != scope or window.scene != scene
    if window.scene != scene:
        bridge.bind("")
        window.scene = scene
    region = next((region for region in area.regions if region.type == "WINDOW"), None)
    with bpy.context.temp_override(window = window, area = area, region = region):
        if bpy.context.scene != scene:
            raise RuntimeError("Could not select this chat's Blender scene.")
        bridge.bind(scope, scene.as_pointer())
        had_objects = bool(scene.objects)
        yield
        if save:
            bridge.save_scene(scope, scene)
        if scene.objects and (switching or not had_objects) and bpy.ops.view3d.view_all.poll():
            bpy.ops.view3d.view_all(center = True)


def tick():
    if bridge is None:
        return None
    window, area = find_target() if bridge.scope or bridge.active else (None, None)
    if bridge.scope and (window is None or window.scene.as_pointer() != bridge.scene):
        bridge.bind("")
    if not bridge.active:
        bridge.idle_redraw_at = 0.0
        return IDLE_PERIOD
    if area:
        view = area.spaces.active.region_3d
        while True:
            try:
                binding, gesture = bridge.gestures.get_nowait()
                if binding != bridge.binding:
                    continue
                apply_gesture(view, gesture)
                bridge.interactive_until = time.monotonic() + INTERACTIVE_SECONDS
            except Empty:
                break
        now = time.monotonic()
        if now + 0.002 >= next_capture and (
            now < bridge.interactive_until or now >= bridge.idle_redraw_at
        ):
            for region in area.regions:
                if region.type == "WINDOW":
                    region.tag_redraw()
            bridge.idle_redraw_at = now + IDLE_REDRAW_PERIOD
    return INPUT_PERIOD


def disconnect():
    global bridge, handle, target
    if bridge:
        bpy.app.driver_namespace.pop(BIND_PREVIEW, None)
        bridge.stop.set()
        bridge.thread.join(timeout = 1.6)
        bridge = None
    if handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
        handle = None
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    free_buffer()
    target = None


def connect(
    pairing,
    area,
    *,
    scene_directory = None,
):
    global bridge, handle, target
    disconnect()
    target = area.as_pointer()
    bridge = Bridge(pairing, scene_directory)
    bpy.app.driver_namespace[BIND_PREVIEW] = bind_model_view
    handle = bpy.types.SpaceView3D.draw_handler_add(capture, (), "WINDOW", "POST_PIXEL")
    bpy.app.timers.register(tick, persistent = True)


class UNSLOTH_OT_pair(bpy.types.Operator):
    bl_idname = "unsloth.preview_pair"
    bl_label = "Connect preview"

    def execute(self, context):
        try:
            connect(context.window_manager.unsloth_preview_pairing, context.area)
        except ValueError:
            self.report({"ERROR"}, "Paste the Blender pairing code from Unsloth Studio.")
            return {"CANCELLED"}
        context.window_manager.unsloth_preview_pairing = ""
        return {"FINISHED"}


class UNSLOTH_OT_disconnect(bpy.types.Operator):
    bl_idname = "unsloth.preview_disconnect"
    bl_label = "Disconnect"

    def execute(self, _context):
        disconnect()
        return {"FINISHED"}


class UNSLOTH_PT_preview(bpy.types.Panel):
    bl_label = "Unsloth Studio Preview"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Unsloth"

    def draw(self, context):
        if bridge:
            self.layout.label(text = bridge.status)
            self.layout.operator("unsloth.preview_disconnect")
        else:
            self.layout.prop(context.window_manager, "unsloth_preview_pairing", text = "Pairing code")
            self.layout.operator("unsloth.preview_pair")


classes = (UNSLOTH_OT_pair, UNSLOTH_OT_disconnect, UNSLOTH_PT_preview)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.unsloth_preview_pairing = StringProperty(
        subtype = "PASSWORD", options = {"SKIP_SAVE"}
    )


def unregister():
    disconnect()
    del bpy.types.WindowManager.unsloth_preview_pairing
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
