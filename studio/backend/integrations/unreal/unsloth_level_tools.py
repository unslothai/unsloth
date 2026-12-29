# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Runs inside the Unreal Editor: Epic's MCP tools cannot save a level."""

import unreal

import toolset_registry
from toolset_registry.registration import Registration


def _current_level_path() -> str:
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    return world.get_outermost().get_name() if world else ""


@unreal.uclass()
class LevelSaveTools(unreal.ToolsetDefinition):
    """Saves the open level and other unsaved assets. StartPIE can crash on a never-saved level."""

    @toolset_registry.tool_call
    @staticmethod
    def get_current_level_path() -> str:
        """Path of the open level.

        Returns:
            '/Temp/...' when never saved."""
        return _current_level_path()

    @toolset_registry.tool_call
    @staticmethod
    def save_current_level_as(level_path: str) -> str:
        """Saves the open level as a new asset.

        Args:
            level_path: New path, e.g. '/Game/Maps/City'.

        Returns:
            The saved path."""
        level_path = level_path.strip().rstrip("/")
        if not level_path.startswith("/Game/"):
            raise RuntimeError(f"{level_path!r}: level_path must start with /Game/")
        current = _current_level_path()
        if level_path != current and unreal.EditorAssetLibrary.does_asset_exist(level_path):
            raise RuntimeError(
                f"{level_path!r} already exists; pick a new path or use save_current_level"
            )
        world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
        if not unreal.EditorLoadingAndSavingUtils.save_map(world, level_path):
            raise RuntimeError(f"Saving the level as {level_path!r} failed; see the editor log")
        if _current_level_path() != level_path:
            unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).load_level(level_path)
        if _current_level_path() != level_path:
            raise RuntimeError(
                f"Saved {level_path!r} but could not open it; {current!r} was left as it is on disk"
            )
        if not unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True):
            raise RuntimeError(
                f"The level was saved as {level_path!r}, but some other assets were not; see the editor log"
            )
        return level_path

    @toolset_registry.tool_call
    @staticmethod
    def save_current_level() -> str:
        """Saves a level that has a path.

        Returns:
            The saved path."""
        path = _current_level_path()
        if path.startswith("/Temp/"):
            raise RuntimeError("This level has never been saved; call save_current_level_as first")
        if not unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True):
            raise RuntimeError("Saving failed; see the editor log")
        return path


_registration = Registration([LevelSaveTools])
_tick_handle = None


def register_when_ready() -> None:
    """Retries until the registry is up."""
    global _tick_handle
    if _registration.register():
        unreal.log("Unsloth: registered unsloth_level_tools.LevelSaveTools")
        return
    if _tick_handle is not None:
        return

    def _retry(_delta_seconds: float) -> None:
        global _tick_handle
        if _registration.register():
            unreal.log("Unsloth: registered unsloth_level_tools.LevelSaveTools")
            unreal.unregister_slate_post_tick_callback(_tick_handle)
            _tick_handle = None

    _tick_handle = unreal.register_slate_post_tick_callback(_retry)
