# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Install in the hosted project's Content/Python and register through init_unreal.py."""

import json
import re

import toolset_registry
from toolset_registry.registration import Registration
import unreal

_MESHES = {
    kind.lower(): f"/Engine/BasicShapes/{kind}"
    for kind in ("Cube", "Sphere", "Cylinder", "Cone", "Plane")
}
_TAG = unreal.Name("UnslothChatActor")


def _add_daylight(actors, sun):
    sun_component = sun.get_component_by_class(unreal.DirectionalLightComponent)
    sun_component.set_mobility(unreal.ComponentMobility.MOVABLE)
    sun_component.set_editor_property("atmosphere_sun_light", True)
    atmosphere = actors.spawn_actor_from_class(unreal.SkyAtmosphere, unreal.Vector())
    atmosphere.set_actor_label("Studio Sky Atmosphere")
    sky_light = actors.spawn_actor_from_class(unreal.SkyLight, unreal.Vector())
    sky_light.set_actor_label("Studio Sky Light")
    component = sky_light.get_component_by_class(unreal.SkyLightComponent)
    component.set_mobility(unreal.ComponentMobility.MOVABLE)
    component.recapture_sky()


def _open_level(scope):
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    world = editor.get_editor_world()
    path = f"/Game/UnslothChats/Chat_{scope}"
    if world.get_outermost().get_name() == path:
        return editor, levels
    if editor.get_game_world():
        raise RuntimeError("Stop Play In Editor before opening another chat's level.")
    if unreal.EditorLoadingAndSavingUtils.get_dirty_map_packages():
        raise RuntimeError("Save the open Unreal level before switching chats.")
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        opened = levels.load_level(path)
    else:
        opened = levels.new_level(path)
        if opened:
            actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
            light = actors.spawn_actor_from_class(
                unreal.DirectionalLight,
                unreal.Vector(0, 0, 700),
                unreal.Rotator(pitch = -40, yaw = -30),
            )
            light.set_actor_label("Studio Sun")
            _add_daylight(actors, light)
            if not levels.save_current_level():
                raise RuntimeError("Could not save the new Unreal level.")
    if not opened or editor.get_editor_world().get_outermost().get_name() != path:
        raise RuntimeError("Could not open this chat's Unreal level.")
    editor.set_level_viewport_camera_info(
        unreal.Vector(820, -910, 665), unreal.Rotator(pitch = -27, yaw = 132)
    )
    return editor, levels


def _set_transform(actor, entry):
    if "location" in entry:
        actor.set_actor_location(unreal.Vector(*entry["location"]), False, True)
    if "scale" in entry:
        actor.set_actor_scale3d(unreal.Vector(*entry["scale"]))
    if "rotation_degrees" in entry:
        pitch, yaw, roll = entry["rotation_degrees"]
        actor.set_actor_rotation(unreal.Rotator(roll = roll, pitch = pitch, yaw = yaw), True)


@unreal.uclass()
class SceneTools(unreal.ToolsetDefinition):
    """Edits native actors in a dedicated Unreal level for each hosted Studio chat."""

    @toolset_registry.tool_call
    @staticmethod
    def connection() -> str:
        """Return the hosted Unreal toolset's connection marker."""
        return "unsloth-hosted-unreal"

    @toolset_registry.tool_call
    @staticmethod
    def scene_operation(scope: str, action: str, payload: str) -> str:
        """Apply a validated hosted-scene operation.

        Args:
            scope: The lowercase SHA-256 of the Studio chat ID.
            action: An operation from the hosted Studio scene tool set.
            payload: JSON arguments for the requested operation.

        Returns:
            JSON describing the level and the operation result.
        """
        if not re.fullmatch(r"[a-f0-9]{64}", scope) or action not in {
            "get_scene",
            "add_actors",
            "update_actors",
        }:
            raise ValueError("Invalid hosted scene request.")
        editor, levels = _open_level(scope)
        if editor.get_game_world():
            raise RuntimeError("Stop Play In Editor before editing the chat level.")
        actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        all_actors = actors.get_all_level_actors()
        owned = {
            actor.get_actor_label(): actor for actor in all_actors if actor.actor_has_tag(_TAG)
        }
        result = {"level": editor.get_editor_world().get_outermost().get_name()}
        if action == "get_scene":
            result["actors"] = [
                {"name": name, "location": [location.x, location.y, location.z]}
                for name, actor in list(owned.items())[:200]
                for location in [actor.get_actor_location()]
            ]
            result["actor_count"] = len(owned)
        else:
            entries = json.loads(payload)["actors"]
            names = [entry["name"] for entry in entries]
            if any(not name.strip() or name.strip() != name for name in names) or len(
                set(names)
            ) != len(names):
                raise ValueError("Use distinct actor names without surrounding whitespace.")
            if action == "add_actors":
                if set(names).intersection(actor.get_actor_label() for actor in all_actors):
                    raise ValueError("Use names that are unused in the current level.")
                meshes = [unreal.load_asset(_MESHES[entry["kind"]]) for entry in entries]
                if any(mesh is None for mesh in meshes):
                    raise RuntimeError("An Unreal basic mesh could not be loaded.")
                with unreal.ScopedEditorTransaction("Add Studio chat actors"):
                    for entry, mesh in zip(entries, meshes):
                        actor = actors.spawn_actor_from_class(
                            unreal.StaticMeshActor, unreal.Vector(*entry["location"])
                        )
                        actor.set_actor_label(entry["name"])
                        actor.set_editor_property("tags", [_TAG])
                        actor.static_mesh_component.set_static_mesh(mesh)
                        _set_transform(actor, entry)
                actors.clear_actor_selection_set()
                result["created"] = names
            else:
                if set(names).difference(owned):
                    raise ValueError("Each name must identify an actor created by this chat.")
                with unreal.ScopedEditorTransaction("Update Studio chat actors"):
                    for entry in entries:
                        _set_transform(owned[entry["name"]], entry)
                result["updated"] = names
            if not levels.save_current_level():
                raise RuntimeError("Actors changed, but Unreal could not save the level.")
        unreal.SystemLibrary.execute_console_command(
            editor.get_editor_world(), f"UnslothPreview.Bind {scope}"
        )
        return json.dumps(result)


_registration = Registration([SceneTools])


def register_when_ready():
    if _registration.register():
        return

    def retry(_delta_seconds):
        if _registration.register():
            unreal.unregister_slate_post_tick_callback(handle)

    handle = unreal.register_slate_post_tick_callback(retry)
