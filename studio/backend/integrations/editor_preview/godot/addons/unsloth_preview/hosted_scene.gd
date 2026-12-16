# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

@tool
extends RefCounted

const DIRECTORY := "res://unsloth_chats"
const TOOL := "unsloth_chat_scene"
var _server: RefCounted
var _scope_pattern := RegEx.create_from_string("^[a-f0-9]{64}$")

func register() -> void:
	var plugin := Engine.get_meta("GodotMCPPlugin", null) as EditorPlugin
	if plugin == null:
		return
	_server = plugin.get("_native_server") as RefCounted
	if _server == null:
		return
	_server.register_tool(TOOL, "Edit a hosted Studio chat's Godot scene", {
		"type": "object",
		"properties": {
			"action": {"type": "string", "enum": ["connection", "get_scene", "add_meshes"]},
			"scope": {"type": "string"},
			"meshes": {"type": "array", "items": {"type": "object"}}
		},
		"required": ["action"]
	}, _apply)

func unregister() -> void:
	if _server:
		_server.unregister_tool(TOOL)
		_server = null

func _apply(args: Dictionary) -> Dictionary:
	var action := str(args.get("action", ""))
	if action == "connection":
		return {"connection": "unsloth-hosted-godot"}
	var scope := str(args.get("scope", ""))
	if _scope_pattern.search(scope) == null or action not in ["get_scene", "add_meshes"]:
		return {"error": "Invalid Studio chat scene operation."}
	var path := DIRECTORY + "/Chat_" + scope + ".tscn"
	if DirAccess.make_dir_recursive_absolute(DIRECTORY) != OK:
		return {"error": "Could not create the Studio chat scene folder."}
	var root := EditorInterface.get_edited_scene_root() as Node3D
	var is_open := root != null and root.scene_file_path == path
	if not is_open:
		# Switch tabs before editing an existing scene so the tool works on the editor's copy.
		if FileAccess.file_exists(path):
			EditorInterface.open_scene_from_path(path)
			root = EditorInterface.get_edited_scene_root() as Node3D
			is_open = root != null and root.scene_file_path == path
			if not is_open:
				return {"error": "Godot is opening the chat scene. Retry the operation."}
		else:
			root = _new_scene()
	var result := {"scene": path}
	var created: Array[Node3D] = []
	if action == "add_meshes":
		var meshes: Variant = args.get("meshes")
		if not meshes is Array or meshes.is_empty() or meshes.size() > 24:
			if not is_open:
				root.free()
			return {"error": "Provide between one and 24 meshes."}
		var names := {}
		for entry: Dictionary in meshes:
			var label := str(entry.name).strip_edges()
			if label.is_empty() or names.has(label) or root.has_node(NodePath(label)):
				if not is_open:
					root.free()
				return {"error": "Use distinct mesh names that are unused in this scene."}
			names[label] = true
		for entry: Dictionary in meshes:
			var node := _mesh_node(entry)
			root.add_child(node)
			node.owner = root
			created.append(node)
		result["created"] = names.keys()
	else:
		var nodes: Array[Dictionary] = []
		for node in root.get_children():
			if node is MeshInstance3D:
				nodes.append({"name": str(node.name), "position": [node.position.x, node.position.y, node.position.z]})
		result["meshes"] = nodes
	if is_open and action == "add_meshes":
		if EditorInterface.save_scene() != OK:
			for node in created:
				node.free()
			return {"error": "Godot could not save the scene."}
	elif not is_open:
		var packed := PackedScene.new()
		var err := packed.pack(root)
		root.free()
		if err != OK or ResourceSaver.save(packed, path) != OK:
			return {"error": "Godot could not save the chat scene."}
		EditorInterface.open_scene_from_path(path)
	EditorInterface.set_main_screen_editor("3D")
	return result

func _new_scene() -> Node3D:
	var root := Node3D.new()
	root.name = "StudioScene"
	var light := DirectionalLight3D.new()
	light.name = "StudioSun"
	light.rotation_degrees = Vector3(-48.0, -28.0, 0.0)
	light.shadow_enabled = true
	root.add_child(light)
	light.owner = root
	var world := WorldEnvironment.new()
	world.name = "StudioEnvironment"
	world.environment = Environment.new()
	world.environment.background_mode = Environment.BG_COLOR
	world.environment.background_color = Color("344766")
	world.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	world.environment.ambient_light_color = Color("d5e4ff")
	world.environment.ambient_light_energy = 0.7
	root.add_child(world)
	world.owner = root
	return root

func _mesh_node(entry: Dictionary) -> MeshInstance3D:
	var node := MeshInstance3D.new()
	node.name = str(entry.name).strip_edges()
	match entry.kind:
		"sphere":
			node.mesh = SphereMesh.new()
		"cylinder":
			node.mesh = CylinderMesh.new()
		"cone":
			var cone := CylinderMesh.new()
			cone.top_radius = 0.0
			node.mesh = cone
		"torus":
			node.mesh = TorusMesh.new()
		_:
			node.mesh = BoxMesh.new()
	var material := StandardMaterial3D.new()
	material.albedo_color = Color.html(entry.color)
	node.material_override = material
	var position: Array = entry.position
	node.position = Vector3(position[0], position[1], position[2])
	var scale: Array = entry.scale
	node.scale = Vector3(scale[0], scale[1], scale[2])
	return node
