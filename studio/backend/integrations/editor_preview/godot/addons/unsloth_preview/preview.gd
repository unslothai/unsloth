# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

@tool
extends EditorPlugin

const HostedScene := preload("hosted_scene.gd")
const FRAME_USEC := 16667
const SYNC_FRAME_USEC := 33334
const MAX_READBACKS := 5
const MAX_ENCODERS := 3
var endpoint := ""
var secret := ""
var instance_id := ""
var binding := ""
var binding_scope := ""
var hosted_scene: RefCounted
var scene_path_pattern := RegEx.create_from_string("^res://unsloth_chats/Chat_([a-f0-9]{64})[.]tscn$")
var active := false
var previous_low_processor_mode := true
var input_busy := false
var frame_busy := false
var next_input := 0
var next_frame := 0
var next_pairing_check := 0
var pairing_file := ""
var host_pairing := ""
var generation := 0
var readbacks := 0
var async_texture := true
var scaled_view: SubViewport
var scaled_rect: TextureRect
var capture_sequence := 0
var latest_sequence := 0
var queued_image: Image
var queued_sequence := 0
var jpeg := PackedByteArray()
var jpeg_sequence := 0
var encode_tasks := {}
var input_request: HTTPRequest
var frame_request: HTTPRequest
var dock: VBoxContainer
var pairing: LineEdit
var status: Label
var last_camera: Camera3D
var last_transform := Transform3D.IDENTITY
var pivot := Vector3.ZERO

func _enter_tree() -> void:
	input_request = HTTPRequest.new()
	frame_request = HTTPRequest.new()
	for request in [input_request, frame_request]:
		request.timeout = 0.75
		request.max_redirects = 0
		request.use_threads = true
		add_child(request)
	input_request.request_completed.connect(_receive_input)
	frame_request.request_completed.connect(_receive_frame)
	dock = VBoxContainer.new()
	dock.name = "Unsloth Preview"
	pairing = LineEdit.new()
	pairing.placeholder_text = "Pairing code from Unsloth Studio"
	pairing.secret = true
	dock.add_child(pairing)
	var connect_button := Button.new()
	connect_button.text = "Connect preview"
	connect_button.pressed.connect(func(): connect_preview(pairing.text))
	dock.add_child(connect_button)
	var disconnect_button := Button.new()
	disconnect_button.text = "Disconnect"
	disconnect_button.pressed.connect(disconnect_preview)
	dock.add_child(disconnect_button)
	status = Label.new()
	status.text = "Disconnected"
	dock.add_child(status)
	add_control_to_dock(DOCK_SLOT_RIGHT_UL, dock)
	if OS.get_environment("UNSLOTH_GODOT_HOSTED_SCENES") == "1":
		hosted_scene = HostedScene.new()
		hosted_scene.call_deferred("register")
		pairing_file = OS.get_environment("UNSLOTH_GODOT_PAIRING_FILE")

func _exit_tree() -> void:
	if hosted_scene:
		hosted_scene.unregister()
	disconnect_preview()
	for task: int in encode_tasks.values():
		WorkerThreadPool.wait_for_task_completion(task)
	encode_tasks.clear()
	remove_control_from_docks(dock)
	dock.queue_free()

func connect_preview(code: String) -> void:
	var parts := code.strip_edges().split(" ", false)
	var local := RegEx.create_from_string("^http://(?:127[.]0[.]0[.]1|\\[::1\\]):[0-9]+/api/editor-preview/adapter/godot/[A-Za-z0-9_-]+$")
	if parts.size() != 2 or local.search(parts[0]) == null:
		status.text = "Paste the Godot pairing code from Unsloth Studio."
		return
	disconnect_preview()
	endpoint = parts[0]
	secret = parts[1]
	instance_id = Crypto.new().generate_random_bytes(16).hex_encode()
	pairing.clear()
	status.text = "Connecting"
	EditorInterface.set_main_screen_editor("3D")

func disconnect_preview() -> void:
	endpoint = ""
	secret = ""
	binding = ""
	binding_scope = ""
	_set_active(false)
	_reset_frames()
	input_busy = false
	frame_busy = false
	last_camera = null
	input_request.cancel_request()
	frame_request.cancel_request()
	status.text = "Disconnected"

func _set_active(is_active: bool) -> void:
	if active == is_active:
		return
	active = is_active
	if active:
		# Keep rendering when the viewer switches focus from Godot to Studio.
		previous_low_processor_mode = OS.low_processor_usage_mode
		OS.low_processor_usage_mode = false
	else:
		OS.low_processor_usage_mode = previous_low_processor_mode

func _headers() -> PackedStringArray:
	var headers := PackedStringArray(["Authorization: Bearer " + secret, "X-Unsloth-Preview-Instance: " + instance_id])
	if not binding.is_empty():
		headers.append("X-Unsloth-Preview-Binding: " + binding)
	return headers

func _update_binding() -> void:
	var root := EditorInterface.get_edited_scene_root()
	var matched := scene_path_pattern.search(root.scene_file_path) if root else null
	var scope := matched.get_string(1) if matched else ""
	if scope == binding_scope:
		return
	input_request.cancel_request()
	frame_request.cancel_request()
	input_busy = false
	frame_busy = false
	_set_active(false)
	_reset_frames()
	binding_scope = scope
	binding = scope + "." + Crypto.new().generate_random_bytes(16).hex_encode() if not scope.is_empty() else ""
	last_camera = null

func _reset_frames() -> void:
	generation += 1
	if scaled_rect:
		scaled_rect.texture = null
	queued_image = null
	jpeg.clear()

func _process(_delta: float) -> void:
	var now := Time.get_ticks_usec()
	if not pairing_file.is_empty() and now >= next_pairing_check:
		next_pairing_check = now + 500000
		if FileAccess.file_exists(pairing_file):
			var code := FileAccess.get_file_as_string(pairing_file).strip_edges()
			if not code.is_empty() and code != host_pairing:
				connect_preview(code)
				if not endpoint.is_empty():
					host_pairing = code
	if endpoint.is_empty():
		return
	if hosted_scene:
		_update_binding()
	if not input_busy and now >= next_input:
		next_input = now + (FRAME_USEC if active else 125000)
		input_busy = input_request.request(endpoint + "/input", _headers()) == OK
	if not active:
		return
	var async_readback := async_texture and RenderingServer.get_rendering_device() != null
	if not async_readback and (queued_image or (frame_busy and not jpeg.is_empty())):
		return
	if now + 1000 >= next_frame and readbacks < (MAX_READBACKS if async_readback else 1):
		next_frame = maxi(now - 4000, next_frame) + (FRAME_USEC if async_readback else SYNC_FRAME_USEC)
		_capture(async_readback)

func _capture(async_readback: bool) -> void:
	var viewport := EditorInterface.get_editor_viewport_3d()
	if not viewport:
		return
	var container := viewport.get_parent() as CanvasItem
	if container and not container.is_visible_in_tree():
		return
	var texture := viewport.get_texture()
	if not texture:
		return
	capture_sequence += 1
	if async_readback:
		readbacks += 1
		RenderingServer.call_on_render_thread(_read_texture.bind(texture.get_rid(), generation, capture_sequence))
		return
	var size := Vector2i(texture.get_size())
	if size.x < 2 or size.y < 2:
		return
	if size.x <= 1280 and size.y <= 720:
		queued_image = texture.get_image()
		queued_sequence = capture_sequence
		_encode_latest()
		return
	readbacks += 1
	# Scale the visible editor texture before transferring pixels to the CPU.
	if not scaled_view:
		scaled_view = SubViewport.new()
		scaled_view.disable_3d = true
		scaled_view.world_2d = World2D.new()
		scaled_view.render_target_update_mode = SubViewport.UPDATE_DISABLED
		add_child(scaled_view)
		scaled_rect = TextureRect.new()
		scaled_rect.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
		scaled_rect.texture_filter = CanvasItem.TEXTURE_FILTER_LINEAR
		scaled_view.add_child(scaled_rect)
	var scale := minf(1280.0 / size.x, 720.0 / size.y)
	scaled_view.size = Vector2i(maxi(2, roundi(size.x * scale)), maxi(2, roundi(size.y * scale)))
	scaled_rect.size = scaled_view.size
	scaled_rect.texture = texture
	scaled_view.render_target_update_mode = SubViewport.UPDATE_ONCE
	RenderingServer.frame_post_draw.connect(_read_scaled.bind(generation, capture_sequence), CONNECT_ONE_SHOT)

func _read_scaled(session: int, sequence: int) -> void:
	var image: Image
	if session == generation and active:
		image = scaled_view.get_texture().get_image()
	_finish_readback(image, session, sequence)

func _read_texture(texture: RID, session: int, sequence: int) -> void:
	var rd := RenderingServer.get_rendering_device()
	var source := RenderingServer.texture_get_rd_texture(texture)
	if source.is_valid() and rd.texture_is_valid(source):
		var format := rd.texture_get_format(source)
		if format.format == RenderingDevice.DATA_FORMAT_R8G8B8A8_UNORM or format.format == RenderingDevice.DATA_FORMAT_R8G8B8A8_SRGB:
			if (format.usage_bits & RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT) != 0:
				var size := Vector2i(format.width, format.height)
				if rd.has_method("texture_get_data_async") and rd.call("texture_get_data_async", source, 0, _read_complete.bind(size, session, sequence)) == OK:
					return
	_finish_readback.call_deferred(null, session, sequence)

func _read_complete(bytes: PackedByteArray, size: Vector2i, session: int, sequence: int) -> void:
	var image: Image
	if bytes.size() == size.x * size.y * 4:
		image = Image.create_from_data(size.x, size.y, false, Image.FORMAT_RGBA8, bytes)
	_finish_readback.call_deferred(image, session, sequence)

func _finish_readback(image: Image, session: int, sequence: int) -> void:
	readbacks -= 1
	if session != generation or not active or sequence <= latest_sequence:
		return
	if not image:
		async_texture = false
		return
	latest_sequence = sequence
	queued_image = image
	queued_sequence = sequence
	_encode_latest()

func _encode_latest() -> void:
	if active and queued_image and encode_tasks.size() < MAX_ENCODERS:
		encode_tasks[queued_sequence] = WorkerThreadPool.add_task(_encode.bind(queued_image, generation, queued_sequence))
		queued_image = null

func _encode(image: Image, session: int, sequence: int) -> void:
	if image.is_empty():
		_finish_encode.call_deferred(PackedByteArray(), session, sequence)
		return
	var size := image.get_size()
	var scale := minf(1.0, minf(1280.0 / size.x, 720.0 / size.y))
	if scale < 1.0:
		image.resize(maxi(1, roundi(size.x * scale)), maxi(1, roundi(size.y * scale)), Image.INTERPOLATE_BILINEAR)
	_finish_encode.call_deferred(image.save_jpg_to_buffer(0.76), session, sequence)

func _finish_encode(bytes: PackedByteArray, session: int, sequence: int) -> void:
	var task: int = encode_tasks.get(sequence, -1)
	if task < 0:
		return
	WorkerThreadPool.wait_for_task_completion(task)
	encode_tasks.erase(sequence)
	if session == generation and active and sequence > jpeg_sequence and not bytes.is_empty():
		jpeg = bytes
		jpeg_sequence = sequence
		_upload_latest()
	_encode_latest()

func _upload_latest() -> void:
	if not active or frame_busy or jpeg.is_empty():
		return
	var headers := _headers()
	headers.append("Content-Type: image/jpeg")
	frame_busy = frame_request.request_raw(endpoint + "/frame", headers, HTTPClient.METHOD_POST, jpeg) == OK
	jpeg = PackedByteArray()

func _receive_frame(_result: int, code: int, _headers_value: PackedStringArray, _body: PackedByteArray) -> void:
	frame_busy = false
	if code == 401 or code == 409:
		disconnect_preview()
		status.text = "Start a new preview in Studio"
	else:
		_upload_latest()

func _receive_input(result: int, code: int, _headers_value: PackedStringArray, body: PackedByteArray) -> void:
	input_busy = false
	if code == 401 or code == 409:
		disconnect_preview()
		status.text = "Start a new preview in Studio"
		return
	if result != HTTPRequest.RESULT_SUCCESS or code != 200:
		_set_active(false)
		status.text = "Waiting for Studio"
		return
	var data: Variant = JSON.parse_string(body.get_string_from_utf8())
	if not data is Dictionary:
		return
	_set_active(bool(data.get("active")))
	status.text = "Live" if active else "Waiting for Studio"
	if active and (data.orbit_x != 0 or data.orbit_y != 0 or data.pan_x != 0 or data.pan_y != 0 or data.zoom != 0):
		_navigate(data)

func _navigate(delta: Dictionary) -> void:
	var viewport := EditorInterface.get_editor_viewport_3d()
	var camera := viewport.get_camera_3d() if viewport else null
	if not camera:
		return
	var transform := camera.global_transform
	if camera != last_camera or not transform.is_equal_approx(last_transform):
		last_camera = camera
		pivot = transform.origin - transform.basis.z * maxf(0.5, transform.origin.length())
	var original := transform.origin - pivot
	var distance := maxf(0.05, original.length())
	var offset := original.rotated(Vector3.UP, -float(delta.orbit_x) * PI)
	offset = offset.rotated(transform.basis.x, -float(delta.orbit_y) * PI)
	if absf(offset.normalized().dot(Vector3.UP)) >= 0.995:
		offset = original
	pivot += (transform.basis.y * float(delta.pan_y) - transform.basis.x * float(delta.pan_x)) * distance * 2
	offset = offset.normalized() * clampf(distance * exp(float(delta.zoom) * 1.7), 0.05, 10000)
	camera.look_at_from_position(pivot + offset, pivot)
	last_transform = camera.global_transform
