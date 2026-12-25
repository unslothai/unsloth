# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Static contracts for focused packaged-desktop reliability behavior."""

import functools
import re
from pathlib import Path
from tests.studio._en_catalog import en_string
from tests.studio._js_source import (
    attribute_expressions,
    binding_joining,
    boolean_table,
    expand_bindings,
    gates_the_markup,
)


REPO = Path(__file__).resolve().parents[2]
FRONTEND = REPO / "studio/frontend/src"
NATIVE_FILES = FRONTEND / "lib/native-files.ts"
CHAT_EXPORT = FRONTEND / "features/chat/utils/export-chat-history.ts"
DATA_TAB = FRONTEND / "features/settings/tabs/data-tab.tsx"
IMPORT_EXPORT_TAB = FRONTEND / "features/settings/tabs/import-export-tab.tsx"
PROMPT_STORAGE = FRONTEND / "features/chat/prompt-storage/prompt-storage-dialog.tsx"

APP_SIDEBAR = FRONTEND / "components/app-sidebar.tsx"
SIDEBAR_PRIMITIVE = FRONTEND / "components/ui/sidebar.tsx"
NAVBAR = FRONTEND / "components/navbar.tsx"
INDEX_CSS = FRONTEND / "index.css"
THREAD = FRONTEND / "components/assistant-ui/thread.tsx"
THREAD_SIDEBAR = FRONTEND / "features/chat/thread-sidebar.tsx"
SHARED_COMPOSER = FRONTEND / "features/chat/shared-composer.tsx"
TITLEBAR = FRONTEND / "components/tauri/window-titlebar.tsx"
SHEET = FRONTEND / "components/ui/sheet.tsx"
RESEARCH_ACTIVITY_PANEL = FRONTEND / "features/chat/components/research-activity-panel.tsx"
RESPONSE_DETAILS_SHEET = FRONTEND / "components/assistant-ui/message-response-details-sheet.tsx"
INTERFACE_SCALE_RUNTIME = FRONTEND / "features/settings/lib/interface-scale-runtime.ts"
NATIVE_DIALOGS = REPO / "studio/src-tauri/src/native_file_dialogs.rs"
NATIVE_CLIPBOARD = REPO / "studio/src-tauri/src/native_clipboard.rs"
TAURI_MAIN = REPO / "studio/src-tauri/src/main.rs"
TAURI_COMMANDS = REPO / "studio/src-tauri/src/commands.rs"
TAURI_UPDATE_CONTEXT = FRONTEND / "hooks/tauri-update-context.ts"
TAURI_UPDATE_HOOK = FRONTEND / "hooks/use-tauri-update.ts"
UPDATE_INSTRUCTIONS = FRONTEND / "features/settings/components/update-studio-instructions.tsx"
DESKTOP_UPDATE_CONTROL = FRONTEND / "features/settings/components/desktop-update-control.tsx"
GENERAL_SETTINGS = FRONTEND / "features/settings/tabs/general-tab.tsx"
DESKTOP_UPDATE_POLICY = REPO / "studio/src-tauri/src/desktop_update_policy.rs"


APP_PROVIDER = FRONTEND / "app/provider.tsx"
ROOT_ROUTE = FRONTEND / "app/routes/__root.tsx"
IMAGES_PAGE = FRONTEND / "features/images/images-page.tsx"
AUDIO_PAGE = FRONTEND / "features/audio/audio-page.tsx"

DIFFUSION_TRAIN_PANEL = FRONTEND / "features/images/train/diffusion-train-panel.tsx"
MEDIA_PAGE_LINK = FRONTEND / "components/media-page-link.tsx"
VIDEO_PAGE = FRONTEND / "features/video/video-page.tsx"
VIDEO_API = FRONTEND / "features/video/api.ts"
RAG_API = FRONTEND / "features/rag/api/rag-api.ts"

REMOTE_ACCESS_SECTION = FRONTEND / "features/settings/components/remote-access-section.tsx"
PASSWORD_DIALOG = FRONTEND / "features/settings/components/change-password-dialog.tsx"
GENERAL_TAB = FRONTEND / "features/settings/tabs/general-tab.tsx"

CLIPBOARD_FILES = FRONTEND / "features/chat/utils/clipboard-files.ts"
CLIPBOARD_PAYLOAD = FRONTEND / "features/chat/utils/clipboard-payload.ts"
TAURI_CAPABILITIES = REPO / "studio/src-tauri/capabilities/default.json"
CHAT_PAGE = FRONTEND / "features/chat/chat-page.tsx"
API_PAGE = FRONTEND / "features/api-monitor/api-monitor-page.tsx"
CHAT_HEADER_MENU = FRONTEND / "features/chat/components/chat-header-menu.tsx"
BROWSER_TOGGLE = FRONTEND / "features/browser/browser-toggle.tsx"
TRAINING_CONFIG_ACTIONS = FRONTEND / "features/studio/wizard/config-actions.tsx"
MARKDOWN_TEXT = FRONTEND / "components/assistant-ui/markdown-text.tsx"
CODE_FILENAME = FRONTEND / "components/assistant-ui/code-filename.ts"
IMAGE = FRONTEND / "components/assistant-ui/image.tsx"
AUDIO_PLAYER = FRONTEND / "components/assistant-ui/audio-player.tsx"


def _scale_constants() -> dict[str, str]:
    """Reads the mac chrome constants from their one source, so 34px is not repeated here."""
    # Raw: native chrome is not UI-scaled, so a respelled 34px must not collapse back here.
    source = _window_chrome_source(INTERFACE_SCALE_RUNTIME)
    numbers = dict(re.findall(r"export const (\w+_PX) = (\d+);", source))
    return {
        name: re.sub(r"\$\{(\w+)\}", lambda m: numbers.get(m.group(1), m.group(0)), body)
        for name, body in re.findall(r"export const (\w+_VAR) = `([^`]+)`;", source)
    }


def _chrome_style_blocks(source: str) -> dict[str, dict[str, str]]:
    """Resolves template and imported constant values, which would otherwise silently read as absent."""
    constants = _scale_constants()

    def resolve(raw: str) -> str:
        raw = raw.strip()
        if raw[:1] in ('"', "`"):
            raw = raw[1:-1]
        return re.sub(
            r"\$\{(\w+)\}", lambda m: constants.get(m.group(1), m.group(0)), constants.get(raw, raw)
        )

    return {
        name: {
            var: resolve(value)
            for var, value in re.findall(r'"(--[\w-]+)":\s*(`[^`]*`|"[^"]*"|\w+)', body)
        }
        for name, body in re.findall(
            r"const (\w+_STYLE) = \{(.*?)\} as CSSProperties;", source, re.S
        )
    }


def _titlebar_nav_button_px(source: str) -> int | None:
    """The navigation button's box, read off the class string that sizes it."""
    match = re.search(r"const buttonClass =\s*\n?\s*\"[^\"]*?size-\[(\d+)px\]", source, re.S)
    return int(match.group(1)) if match else None


def _px(value: str | None) -> int | None:
    """Valid only at 100% scale: the mac chrome runtime divides its px fallback by webview zoom."""
    text = (value or "").strip()
    for pattern in (
        r"(\d+)px",
        r"var\(--[\w-]+,\s*(\d+)px\)",
    ):
        match = re.fullmatch(pattern, text)
        if match:
            return int(match.group(1))
    match = re.fullmatch(r"calc\((\d+)px\s*\+\s*var\(--[\w-]+,\s*(\d+)px\)\)", text)
    return int(match.group(1)) + int(match.group(2)) if match else None


def test_desktop_update_offer_remains_actionable_from_settings():
    provider = _ui_source(APP_PROVIDER)
    context = _ui_source(TAURI_UPDATE_CONTEXT)
    hook = _ui_source(TAURI_UPDATE_HOOK)
    settings = _ui_source(DESKTOP_UPDATE_CONTROL)

    assert "<TauriUpdateContext.Provider value={update}>" in provider
    context_start = provider.index("<TauriUpdateContext.Provider value={update}>")
    context_end = provider.index("</TauriUpdateContext.Provider>", context_start)
    assert "{appContent}" in provider[context_start:context_end]
    assert "appContent={" in provider
    assert "useContext(TauriUpdateContext)" in context
    # Scoped: bare substrings also match setTimeout(checkForUpdate, 5000) and installUpdate().
    assert "checkForUpdate," in hook.split("  return {", 1)[1]
    manual = hook.split("async function checkForUpdate()", 1)[1]
    assert "checkedRef.current = true;" in manual.split("try {", 1)[0]
    offer = hook.split("function offerUpdate", 1)[1].split("\n  }", 1)[0]
    assert "setDismissed(false);" in offer
    assert "isNewOffer" in offer
    assert "const available = update.info !== null && !checking;" in settings
    assert "void update.installUpdate();" in settings
    assert "void update.checkForUpdate();" in settings


def test_desktop_update_search_has_a_stable_general_tab_destination():
    general = _ui_source(GENERAL_SETTINGS)

    assert 'data-settings-label={t("settings.about.updates")}' in general
    assert "<DesktopUpdateControl />" in general


def test_desktop_update_keeps_the_in_app_path_on_a_guessed_policy():
    """A guessed policy must keep the in-app path, or Settings reports up to date while one waits."""
    hook = _ui_source(TAURI_UPDATE_HOOK)
    policy = _ui_source(DESKTOP_UPDATE_POLICY)

    assert "resolved: boolean" in hook
    assert "resolved: false" in hook

    manual_branch = hook.split("async function checkForUpdate()", 1)[1].split(
        'if (policy.mode === "manual_linux_package") {',
        1,
    )[1]
    give_up = manual_branch.split("checkDesktopUpdate()", 1)[0]
    assert "if (resolved) {" in give_up
    assert 'updateStatus("idle");' in give_up
    assert "await checkDesktopUpdate();" in manual_branch
    # The Rust command self-gates on the real OS, so it is safe to consult first.
    manual_cmd = policy.split("async fn check_desktop_manual_update", 1)[1]
    assert "ManualLinuxPackage" in manual_cmd.split("{", 1)[1][:400]


def test_settings_update_button_is_inert_while_an_install_runs():
    settings = _ui_source(DESKTOP_UPDATE_CONTROL)

    assert 'update.status === "updating-backend"' in settings
    assert 'update.status === "downloading"' in settings
    assert 'update.status === "installing"' in settings
    assert "disabled={busy}" in settings
    assert "aria-busy={busy}" in settings


def test_desktop_update_check_failures_are_retryable():
    hook = _ui_source(TAURI_UPDATE_HOOK)
    settings = _ui_source(DESKTOP_UPDATE_CONTROL)
    policy = _ui_source(DESKTOP_UPDATE_POLICY)

    assert "setCheckError(String(e));" in hook
    assert "update.checkError !== null" in settings
    assert 't("settings.about.update.retryCheck")' in settings
    assert "description = update.checkError ?? label;" in settings
    assert 't("settings.about.update.desktopCheckFailedDescription")' not in settings
    assert "server returned HTTP {status}" in policy
    request = policy.split("let response = client", 1)[1].split("let metadata", 1)[0]
    assert ".map_err(" in request
    assert "return Ok(None);" not in request


def test_file_actions_route_through_native_commands_only_in_tauri():
    helper = _ui_source(NATIVE_FILES)
    history = _ui_source(CHAT_EXPORT)
    # Chat import moved from the Data page to Import & export (#21956), as a file or folder batch.
    import_tab = _ui_source(IMPORT_EXPORT_TAB)
    prompt_storage = _ui_source(PROMPT_STORAGE)

    projects = _ui_source(FRONTEND / "features/chat/projects-page.tsx")

    assert 'invoke<string | null>("save_native_file", bytes, {' in helper
    assert '"x-unsloth-default-name"' in helper
    assert "Array.from(new Uint8Array" not in helper
    assert 'invoke<NativeChatImport | null>("pick_native_chat_import")' in helper
    assert "if (isTauri)" in helper
    assert 'document.createElement("a")' in helper
    assert "DownloadCancelledError" in helper
    assert "throw new DownloadCancelledError()" in helper
    assert "return savedPath !== null" not in helper

    assert helper.index("if (isTauri)") < helper.index("  const blob =")
    # Chat backups stream through bounded IPC chunks (#19372); either native-files helper is the native boundary.
    assert 'from "@/lib/native-files"' in history
    assert "downloadFile(" in history or "downloadBlobStreaming(" in history
    assert 'invoke<string | null>("begin_native_file_save"' in helper
    assert "downloadFile(" in prompt_storage
    assert "pickNativeChatImportBatch(" in import_tab
    assert 'invoke<NativeChatImportBatch | null>("pick_native_chat_import_batch"' in helper
    assert "if (!isTauri)" in import_tab

    assert "pickNativeChatImport" in projects
    assert "if (!isTauri)" in projects
    assert 'type="file"' in import_tab
    assert "accept={CHAT_IMPORT_ACCEPT}" in import_tab
    assert "accept={CHAT_IMPORT_ACCEPT}" in projects
    import_chats = _ui_source(FRONTEND / "features/chat/utils/import-chats.ts")
    web = re.search(r'export const CHAT_IMPORT_ACCEPT = "([^"]+)";', import_chats)
    native_dialogs = _ui_source(NATIVE_DIALOGS)
    native = re.search(r"CHAT_IMPORT_EXTENSIONS: &\[&str\] =\s*&\[([^\]]+)\]", native_dialogs)
    assert web and native
    web_exts = {ext.lstrip(".") for ext in web.group(1).split(",")}
    # The browser picker and the native dialog accept the same files; #21957 added .zip to both.
    assert web_exts == set(re.findall(r'"([a-z0-9]+)"', native.group(1)))
    assert {"json", "jsonl", "ndjson", "csv", "md", "markdown"} <= web_exts
    assert "InvokeBody::Raw" in native_dialogs

    assert ".tempfile_in(parent)" in native_dialogs
    assert ".persist(&path)" in native_dialogs
    assert "fs::write(&path, content)" not in native_dialogs


def test_media_galleries_save_natively_with_feedback():
    images_page = _ui_source(IMAGES_PAGE)
    video_page = _ui_source(VIDEO_PAGE)
    reencode = images_page.split("async function encodeExport(", 1)[1].split(
        "\n}\n\nasync function downloadImage", 1
    )[0]
    download = images_page.split("async function downloadImage(", 1)[1].split(
        "\n}\n\nfunction formatTimestamp", 1
    )[0]
    video_download = video_page.split("const handleDownload = useCallback(", 1)[1].split(
        "\n\n  const handleDelete", 1
    )[0]

    assert "await downloadUrl(src, filename);" in download
    # WebKit cannot refetch the cached object URL, so only the unstamped browser PNG reuses src.
    assert 'await downloadFile(output, filename, output.type || "image/png");' in download
    assert "await fetchGalleryBlob(image.url)" in download
    assert "if (src && !isTauri)" in download
    assert "blob.type !== `image/${format}`" in reencode
    assert "isDownloadCancelled(error)" in download
    assert "const savedFileName = await downloadFile(" in download
    assert "if (savedFileName !== undefined)" in download
    assert 'toast.success("Image saved", { description: savedFileName });' in download
    assert 'document.createElement("a")' not in download

    assert "return downloadFile(blob, exportFilename(video, format), blob.type);" in video_page
    assert "const savedFileName = await downloadVideo(" in video_download
    assert "if (savedFileName !== undefined)" in video_download
    assert 'toast.success("Video saved", { description: savedFileName });' in video_download
    assert "function saveLink(" not in video_page


def test_audio_clips_and_stems_save_natively():
    save_audio = _ui_source(FRONTEND / "features/audio/save-audio.ts")
    helper = _ui_source(NATIVE_FILES)
    dialogs = _ui_source(NATIVE_DIALOGS)
    main_rs = (REPO / "studio/src-tauri/src/main.rs").read_text(encoding = "utf-8")

    # desktop re-reads blob URLs because the page CSP blocks fetch()
    assert 'isTauri && url.startsWith("blob:")' in save_audio
    assert "await downloadBlobStreaming(blob, filename)" in save_audio
    assert "savedFileName = await downloadUrl(url, filename);" in save_audio
    assert 'toast.success("Audio saved", { description: savedFileName });' in save_audio
    assert "if (isDownloadCancelled(error)) return;" in save_audio
    # tests/audio-stem-mixer-state.test.ts forbids raw anchors in features/audio
    for page in ("hooks/use-audio-gallery.tsx", "pages/separate-page.tsx"):
        assert "saveAudio(" in _ui_source(FRONTEND / "features/audio" / page)

    streaming = helper[helper.index("export async function downloadBlobStreaming") :]
    assert ".slice(offset, offset + NATIVE_FILE_CHUNK_BYTES)" in streaming
    assert "NATIVE_FILE_CHUNK_BYTES" in streaming
    assert "await content.arrayBuffer()" not in streaming
    for command in (
        "begin_native_file_save",
        "append_native_file_save_chunk",
        "finish_native_file_save",
        "cancel_native_file_save",
    ):
        assert f'"{command}"' in streaming
        assert f"native_file_dialogs::{command}," in main_rs
    assert "MAX_NATIVE_FILE_SAVE_CHUNK_BYTES" in dialogs
    assert "staged_temp_file(&destination)" in dialogs
    assert "spawn_blocking(move || append_native_save" in dialogs


def test_chat_exports_await_native_saves_and_markdown_uses_shared_helper():
    prompt_storage = _ui_source(PROMPT_STORAGE)
    thread = _ui_source(THREAD)
    thread_sidebar = _ui_source(THREAD_SIDEBAR)
    shared_composer = _ui_source(SHARED_COMPOSER)

    data_tab = _ui_source(DATA_TAB)
    projects = _ui_source(FRONTEND / "features/chat/projects-page.tsx")
    assert "async function downloadBlob(" in prompt_storage
    download_blob = prompt_storage.split("async function downloadBlob(", 1)[1].split("\n}\n", 1)[0]
    assert "await downloadFile(" in download_blob
    assert "catch (error)" not in download_blob
    assert "isDownloadCancelled(error)" in prompt_storage

    # #12122 moved chat export into the Library and project menu
    chats_library = _ui_source(FRONTEND / "features/library/chats/chats-library.tsx")
    project_menu = _ui_source(FRONTEND / "features/chat/components/project-menu-items.tsx")
    for source in (thread, thread_sidebar, shared_composer, data_tab, projects):
        assert "isDownloadCancelled(error)" in source
    assert "if (!isDownloadCancelled(err)) toast.error(" in chats_library
    assert "if (!isDownloadCancelled(error)) toast.error(" in project_menu
    assert "const handleExport = useCallback(async () =>" in prompt_storage
    assert prompt_storage.count("await export") >= 12
    # One native save at a time: concurrent exports would open the dialogs together.
    assert "for (const id of threadIds) await exportConversationByFormat(" in chats_library
    assert "await exportThreads(" in chats_library
    assert not re.search(r"Promise\.\w+\((?:(?!;).)*?\bexport\w*\(", chats_library, re.S)
    assert "await exportThreads(" in project_menu
    assert prompt_storage.count("await downloadBlob(") >= 5

    assert "await downloadBlob(zipped," in prompt_storage
    assert "new Blob([zipped]" not in prompt_storage
    assert "Promise.all(ids.map((id) => fn(id)))" not in thread_sidebar
    assert "for (const id of ids)" in thread_sidebar
    assert "Promise.all(exportThreadIds.map((id) => fn(id)))" not in shared_composer
    assert "for (const id of exportThreadIds)" in shared_composer
    assert "onExport={exportMessageMarkdown}" in thread
    assert '"text/markdown"' in thread
    assert "downloadFile(" in thread


def test_generated_download_buttons_use_the_native_save_boundary():
    helper = _ui_source(NATIVE_FILES)
    training = _ui_source(TRAINING_CONFIG_ACTIONS)
    markdown = _ui_source(MARKDOWN_TEXT)
    image = _ui_source(IMAGE)
    audio = _ui_source(AUDIO_PLAYER)

    assert "downloadFile(bytes, filename" in helper
    assert "browserUrlDownload(url, filename)" in helper
    assert "if (!isTauri)" in helper
    assert "downloadFile(yaml, filename" in training
    assert "downloadFile(text, filename" in markdown
    # Snippet names are shared with the chat Files menu, so they live in code-filename.ts.
    code_filename = _ui_source(CODE_FILENAME)
    assert 'import { getCodeFilename } from "./code-filename";' in markdown
    assert "getCodeFilename(language)" in markdown
    assert "fallbackExt" in code_filename
    assert 'rust: "rs"' in code_filename
    assert "downloadUrl(part.image, filename)" in image
    assert "urlToBlob(part.image)" in image
    assert "downloadUrl(src, filename)" in audio
    assert 'filename = "generated-audio.wav"' in audio

    tauri_config = (REPO / "studio/src-tauri/tauri.conf.json").read_text(encoding = "utf-8")
    assert "connect-src 'self' ipc: http://ipc.localhost" in tauri_config

    for source in (training, markdown, image, audio):
        assert 'document.createElement("a")' not in source
        assert "isDownloadCancelled(error)" in source


def test_gallery_video_links_are_absolute_and_saved_natively():
    video_api = _ui_source(VIDEO_API)
    video_page = _ui_source(VIDEO_PAGE)
    rag_api = _ui_source(RAG_API)

    # The link is minted relative; under Tauri a relative src resolves to the SPA shell.
    assert "return apiUrl(body.url);" in video_api
    assert 'from "@/lib/api-base"' in video_api
    assert "return apiUrl(data.url);" in rag_api

    # Cross-origin links disable the download attribute. Streaming, not downloadUrl: clips
    # are too big to buffer for IPC.
    helper = _ui_source(NATIVE_FILES)
    assert "downloadUrlStreaming(src, exportFilename(video, format))" in video_page
    assert '"save_native_file_from_url"' in helper
    assert "isDownloadCancelled(err)" in video_page
    assert "return downloadFile(blob, exportFilename(video, format), blob.type);" in video_page
    assert "URL.createObjectURL(blob)" not in video_page

    # media-src, not just connect-src: the signed link is played by an element.
    tauri_config = (REPO / "studio/src-tauri/tauri.conf.json").read_text(encoding = "utf-8")
    assert (
        "media-src 'self' data: blob: https: http://localhost:* http://127.0.0.1:*" in tauri_config
    )

    dialogs = _ui_source(NATIVE_DIALOGS)
    assert '("MPEG-4 video or audio", filter_extensions(["m4a", "mp4"]))' in dialogs
    assert '("WebM video or audio", filter_extensions(["webm"]))' in dialogs
    assert "async fn stream_url_to_path" in dialogs
    # Parsed, not sliced: in http://127.0.0.1:8888@evil.test the loopback part is userinfo.
    assert "reqwest::Url::parse(url)" in dialogs
    assert "parsed.username().is_empty()" in dialogs
    assert "parsed.password().is_some()" in dialogs
    # The chooser comes first, or the user waits on the body before being asked where.
    streaming = dialogs[dialogs.index("pub async fn save_native_file_from_url") :]
    assert streaming.index(".save_file(") < streaming.index("stream_url_to_path(&url")
    # No proxy and no redirects (would leave loopback). read_timeout bounds each chunk, so a
    # quiet backend cannot hang the save but a large clip finishes.
    loopback = (REPO / "studio/src-tauri/src/loopback_http.rs").read_text(encoding = "utf-8")
    assert "fn streaming_client" in loopback
    assert "redirect(reqwest::redirect::Policy::none())" in loopback
    assert ".read_timeout(read_timeout)" in loopback
    assert ".timeout(" not in loopback.split("fn streaming_client")[1]
    assert loopback.count(".no_proxy()") == 2
    assert "loopback_http::streaming_client" in dialogs
    main_rs = (REPO / "studio/src-tauri/src/main.rs").read_text(encoding = "utf-8")
    assert "native_file_dialogs::save_native_file_from_url," in main_rs


def test_clipboard_file_paste_is_bounded_and_wired_to_both_composers():
    helper = _ui_source(CLIPBOARD_FILES) + _ui_source(CLIPBOARD_PAYLOAD)
    thread = _ui_source(THREAD)
    shared_composer = _ui_source(SHARED_COMPOSER)
    capabilities = _ui_source(TAURI_CAPABILITIES)

    for contract in (
        "clipboardData.files",
        "clipboardData.items",
        "item.getAsFile()",
        "file.size > 0",
        'clipboardData.getData("text/plain")',
        "event.isTrusted",
        "event.defaultPrevented",
        'types.includes("files")',
        'type.includes("uri-list")',
        '"read_native_clipboard_files"',
        "decodeBase64Bytes(file.base64)",
        "new File([bytes], file.name",
        "MAX_CLIPBOARD_BYTES",
        'import("@tauri-apps/plugin-clipboard-manager")',
        "await readImage()",
        "rgba.byteLength !== expectedRgbaBytes",
        "await image.close()",
    ):
        assert contract in helper

    assert "addAttachmentOnPaste={false}" in thread
    assert "onPaste={handleFilePaste}" in thread
    assert "pasteClipboardFiles" in thread
    assert "aui.composer().addAttachment(file)" in thread
    assert "onPaste={handleFilePaste}" in shared_composer
    assert "pasteClipboardFiles" in shared_composer
    # An untracked add must sit inside trackAttaching or a send can race the paste.
    paste = shared_composer[shared_composer.index("const handleFilePaste") :]
    paste = paste[: paste.index("\n  );\n")]
    assert "pasteClipboardFiles(" in paste
    added = re.findall(r"\b(addFiles|addFilesUntracked)\(files\)", paste)
    assert added, "the compare composer's paste handler no longer adds the pasted files"
    if "addFilesUntracked" in added:
        assert "trackAttaching(" in paste
    assert capabilities.count('"clipboard-manager:allow-read-image"') == 1
    assert '"clipboard-manager:allow-read-text"' not in capabilities


def test_native_clipboard_bridge_is_bounded_and_registered():
    native_clipboard = _ui_source(NATIVE_CLIPBOARD)
    tauri_main = _ui_source(TAURI_MAIN)

    for contract in (
        "MAX_CLIPBOARD_FILES",
        "MAX_CLIPBOARD_URI_BYTES",
        "MAX_CLIPBOARD_TOTAL_BYTES",
        "MAX_CLIPBOARD_SOURCE_BYTES",
        "MAX_CLIPBOARD_RGBA_BYTES",
        ".take(limit + 1)",
        ".wait_for_uris()",
        ".wait_for_targets()",
        'contains("copied-files")',
        "open_regular_clipboard_file(&path)",
        '"/proc/self/fd/{}"',
        ".wait_for_image()",
        "glib::filename_from_uri",
        "glib::MainContext::default().invoke",
        "arboard::Clipboard::new()",
        "BASE64.encode(bytes)",
        "tauri::ipc::Response::new(png)",
    ):
        assert contract in native_clipboard

    assert "native_clipboard::read_native_clipboard_files" in tauri_main
    assert "native_clipboard::read_native_clipboard_png" in tauri_main


def test_mac_dock_reopens_hidden_main_window():
    source = _ui_source(TAURI_MAIN)
    show_helper = source.split("fn show_main_window", 1)[1].split("\n}\n", 1)[0]
    run_handler = source.split(".run(|app, event|", 1)[1]

    for action in ("window.show()", "window.unminimize()", "window.set_focus()"):
        assert action in show_helper
    assert "tauri::RunEvent::Reopen" in run_handler
    assert "has_visible_windows: false" in run_handler
    reopen_handler = run_handler.split("tauri::RunEvent::Reopen", 1)[1].split("=>", 1)[1]
    assert "show_main_window(app)" in reopen_handler


def test_windows_browser_guard_runs_only_in_release_builds():
    # WebView2 is not reachable from Python, so pin the release-only call.
    source = _ui_source(TAURI_MAIN)

    assert "fn setup_windows_browser_guards" in source
    before_call = source.split("setup_windows_browser_guards(app)?;", 1)[0]
    assert before_call.rstrip().endswith("#[cfg(all(windows, not(debug_assertions)))]")


def test_desktop_manages_the_remote_password_through_the_account_dialog():
    section = _ui_source(REMOTE_ACCESS_SECTION)
    dialog = _ui_source(PASSWORD_DIALOG)

    row = section.split("function RemotePasswordRow", 1)[1].split(
        "export function RemoteAccessSection", 1
    )[0]
    assert "if (!(isTauri && status)) {" in row
    assert "initial={status.passwordPending}" in row
    assert "<RemotePasswordRow status={status} onDone={refreshStatus} />" in section
    assert "{isTauri && isOwner ? null : (" in _ui_source(GENERAL_TAB)
    refresh = section.split("const refreshStatus = useCallback(", 1)[1].split("}, []);", 1)[0]
    assert "mutationEpoch.current += 1;" in refresh
    assert "setPollRevision(" in refresh
    body = dialog.split("function changePasswordBody", 1)[1].split("function dialogCopy", 1)[0]
    assert '? [["new_password", nextPassword]]' in body
    assert '["current_password", currentPassword],' in body
    post = dialog.split("function postChangePassword", 1)[1].split(
        "async function requestPasswordChange", 1
    )[0]
    assert '? "/api/auth/desktop-initial-password"' in post
    assert ': "/api/auth/change-password",' in post
    assert "{initial ? null : (" in dialog
    assert "if (!initial && currentPassword.length < MIN_PASSWORD_LENGTH)" in dialog
    submitted = dialog.split("async function submit", 1)[1].split("\n  }", 1)[0]
    assert "storeAuthTokens(accessToken, refreshToken)" in submitted
    assert "onDone?.()" in submitted


def test_desktop_startup_waits_for_auth_without_intermediate_handoff():
    source = _ui_source(APP_PROVIDER)

    # Pin the condition (desktopAuthReady), not the gate's name, which has been renamed.
    gate = binding_joining(source, "&&", {'status === "running"', "desktopAuthReady"})
    assert gate, "no binding requires both a running status and desktopAuthReady"
    assert gates_the_markup(
        source, gate
    ), f"{gate} is computed but does not condition the mount in the markup"
    assert "Preparing Unsloth" not in source
    assert "Signing in to desktop session" not in source
    assert "desktopBooting" not in source
    assert "showInteractiveApp" not in source
    assert "<NativeIntentDrain />" in source
    assert "{children}" in source


def test_full_app_layout_uses_its_own_initialized_marker():
    source = _ui_source(APP_PROVIDER)

    assert 'invoke<boolean>("has_initialized_app_window_layout")' in source
    setup_layout = source.split("async function showSetupWindow", 1)[1].split(
        "async function enforceWindowSizeBounds", 1
    )[0]
    reset_call = 'invoke("reset_app_window_layout_initialized")'
    assert reset_call in setup_layout
    assert setup_layout.index(reset_call) < setup_layout.index("placeWindow(")
    assert 'invoke("mark_app_window_layout_initialized")' in source
    assert "hasInitializedAppLayout && hasSavedState" in source


def test_first_app_layout_survives_a_stale_setup_window_size():
    source = _ui_source(APP_PROVIDER)
    bounds_helper = source.split("async function enforceWindowSizeBounds", 1)[1].split(
        "async function applyAppWindowLayout", 1
    )[0]
    app_layout = source.split("async function applyAppWindowLayout", 1)[1].split(
        "async function showWindowFallback", 1
    )[0]

    assert "requestedSize: LogicalWindowSize = bounds.minimum" in bounds_helper
    assert "constrainWindowSize(currentSize, requestedSize, bounds)" in bounds_helper
    assert "const cssSafeLogicalWidth = measured.monitor" in app_layout
    first_size_call = app_layout.split("requestedSize = calculateFirstAppWindowSize(", 1)[1].split(
        ");", 1
    )[0]
    assert "measured.bounds," in first_size_call
    assert "cssSafeLogicalWidth," in first_size_call
    assert "finalizeAppWindowLayout({" in app_layout
    assert "enforceWindowSizeBounds(" in app_layout
    finalize_call = app_layout.split("finalizeAppWindowLayout({", 1)[1].split("});", 1)[0]
    assert "measured," in finalize_call
    bounds_call = app_layout.split("enforceWindowSizeBounds(", 1)[1].split(");", 1)[0]
    assert "bounds," in bounds_call
    assert "requestedSize," in bounds_call


def test_expanded_titlebar_button_and_corner_match_sidebar_edge():
    source = _ui_source(TITLEBAR)

    # Read raw: the slot must stay `max(7rem, calc(7rem * scale))`; a bare 7rem is overrun
    # by the scaling buttons at larger settings.
    assert re.search(
        r"showSidebarSurface && !pinned\s*\?\s*"
        r'"max\(\s*7rem\s*,\s*calc\(\s*7rem\s*\*\s*var\(\s*--ui-space-scale\s*,\s*1\s*\)\s*\)\s*\)"'
        r"\s*:\s*sidebarWidth",
        TITLEBAR.read_text(encoding = "utf-8"),
    ), "the unpinned sidebar surface no longer sizes the titlebar navigation slot from 7rem"
    assert "style={{ width: titlebarNavigationWidth }}" in source
    assert "left: titlebarNavigationWidth" in source
    assert "<DesktopTitlebarNavigation" in source
    assert "const cornerLeft = `calc(${sidebarWidth} - 1px)`;" in source

    assert 'data-slot="window-titlebar-decoration"' in source
    decoration = source.split('data-slot="window-titlebar-decoration"', 1)[1].split("<header", 1)[0]
    assert (
        'className="pointer-events-none absolute inset-x-0 '
        'top-[var(--studio-custom-titlebar-height)] z-[45] h-[12px]"' in decoration
    )
    assert (
        '"absolute top-0 right-0 h-[12px] border-t border-sidebar-edge dark:border-transparent",'
        in decoration
    )
    # A border lighter than both surfaces reads as a white line on Windows.
    assert "dark:border-white" not in decoration
    assert "dark:border-t-white" not in decoration
    # Pinned, it is the sidebar's full-height edge: dark has no sidebar border-r to continue it.
    assert re.search(r'pinned &&\s*"rounded-tl-md border-l"', decoration)
    assert re.search(
        r'className="absolute top-\[12px\] '
        r"h-\[calc\(100dvh-var\(--studio-custom-titlebar-height\)-12px\)\] "
        r'w-0 border-l border-sidebar-edge dark:border-transparent"\s*'
        r"style=\{\{ left: cornerLeft \}\}",
        decoration,
    )
    assert "style={{ left: pinned ? cornerLeft : 0 }}" in decoration
    assert "style={{ left: cornerLeft }}" in decoration
    # The sidebar-coloured mask outside the corner only appears when pinned.
    assert decoration.count("{pinned && (") == 2
    assert "transparent_11px,var(--color-sidebar)_12px" in decoration


def test_desktop_titlebar_separates_navigation_from_sidebar_brand():
    titlebar = _ui_source(TITLEBAR)
    sidebar = _ui_source(APP_SIDEBAR)
    header = sidebar.split("<SidebarHeader", 1)[1].split("</SidebarHeader>", 1)[0]

    lucide = re.search(r"import \{([^}]*)\} from \"lucide-react\";", titlebar)
    assert lucide is not None, "titlebar no longer imports from lucide-react"
    icons = {name.strip() for name in lucide.group(1).split(",")}
    assert {"ArrowLeft", "ArrowRight"} <= icons, icons
    assert "<ArrowLeft" in titlebar
    assert "<ArrowRight" in titlebar
    assert "window.history.back()" in titlebar
    assert "window.history.forward()" in titlebar
    assert 'src="/circle-logo-small.png"' in header
    assert header.index("<DesktopTitlebarNavigation") < header.index('src="/circle-logo-small.png"')


def _new_chat_button_class_tokens(chat_page: str) -> list[str]:
    label = chat_page.index('aria-label={t("chatPage.newChat")}')
    start = chat_page.rindex("<Button", 0, label)
    # First `>` outside braces and quotes: arrow functions in props hold `>`.
    depth, quote, end = 0, "", start
    for end in range(start, len(chat_page)):
        ch = chat_page[end]
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "\"'`":
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == ">" and depth == 0:
            break
    assert label < end, "the New chat aria-label is not on the <Button> opening tag"
    match = re.search(r'className="([^"]*)"', chat_page[start:end])
    assert match, "the New chat button has no static className"
    return match.group(1).split()


def _aria_label_count(source: str, label: str) -> int:
    """aria-labels reading `label`, written literally or as a t("key") call en.ts maps to it."""
    count = source.count(f'aria-label="{label}"')
    for call in re.finditer(r"""aria-label=\{t\(\s*["']([\w.]+)["']\s*\)\}""", source):
        try:
            count += en_string(call.group(1)) == label
        except (KeyError, ValueError):
            continue
    return count


def test_aria_labels_are_counted_literally_and_through_the_catalog():
    both = 'aria-label="Go back" aria-label={t("desktopShell.goBack")} aria-label={t("desktopShell.goForward")}'
    assert _aria_label_count(both, "Go back") == 2
    assert _aria_label_count(both, "Go forward") == 1
    assert _aria_label_count('aria-label={t("no.such.key")}', "Go back") == 0


def test_collapsed_tauri_keeps_history_arrows_and_adds_new_chat_by_model_picker():
    titlebar = _ui_source(TITLEBAR)
    chat_page = _ui_source(CHAT_PAGE)
    navigation = titlebar.split("export function DesktopTitlebarNavigation", 1)[1].split(
        "export function WindowTitlebar", 1
    )[0]

    assert "{expanded && (" not in navigation
    assert _aria_label_count(navigation, "Go back") == 1
    assert _aria_label_count(navigation, "Go forward") == 1

    assert "inline-flex size-[30px] shrink-0" in navigation

    assert navigation.count("onDoubleClick={stopTitlebarDrag}") == 3
    assert "maximized" not in navigation
    assert "const maximizeRefreshSequence = useRef(0);" in titlebar
    assert "const scheduleMaximizedRefresh = useCallback" in titlebar
    assert "window.setTimeout(() =>" in titlebar
    assert "scheduleMaximizedRefresh();" in titlebar

    # The navigation inset is a computed style not decidable from source; not asserted here.
    assert 'isTauri && !isMobile && !pinned && view.mode !== "compare"' in chat_page

    assert "pl-[var(--studio-collapsed-chat-controls-inset,0.75rem)]" in chat_page
    # 78 (traffic lights) + 6 + three 30px buttons, each followed by the 4px gap.
    insets = {
        name: _px(values["--studio-collapsed-chat-controls-inset"])
        for name, values in _chrome_style_blocks(_ui_source(APP_PROVIDER)).items()
        if "--studio-mac-traffic-light-inset" in values
    }
    assert insets, "no style block sets both the traffic-light and collapsed-controls insets"
    assert set(insets.values()) == {186}, insets
    assert 'aria-label={t("chatPage.newChat")}' in chat_page
    new_chat_tokens = _new_chat_button_class_tokens(chat_page)
    assert "!size-[30px]" in new_chat_tokens, new_chat_tokens
    assert "rounded-full" in new_chat_tokens, new_chat_tokens
    assert "text-muted-foreground" in new_chat_tokens, new_chat_tokens
    # The model picker moved into the composer; New chat leads the header's model controls.
    new_chat_click = chat_page.index("onClick={handleDesktopNewChat}")
    controls = chat_page.index('data-chat-model-controls=""')
    assert controls < new_chat_click < chat_page.index("<ChatModelNotice", new_chat_click)
    assert "<ModelSelector" not in chat_page[controls:new_chat_click]


def test_tauri_collapse_removes_the_icon_rail_but_web_keeps_it():
    titlebar = _ui_source(TITLEBAR)
    app_sidebar = _ui_source(APP_SIDEBAR)
    primitive = _ui_source(SIDEBAR_PRIMITIVE)
    navbar = _ui_source(NAVBAR)

    assert "collapseToZero={isTauri}" in app_sidebar
    assert "collapseToZero = false" in primitive
    assert 'collapseToZero ? "w-0" : "w-(--sidebar-width-icon)"' in primitive
    assert "usesNativeMacTitlebar && !pinned" in navbar
    assert "<DesktopTitlebarNavigation" in navbar

    assert "top-px z-[60]" in navbar
    assert f"z-40 {_BAR_HEIGHT}" in navbar

    assert "windowFocused" not in navbar
    assert "bg-[#d0d0d0]" not in navbar
    assert "translate-y-[var(--studio-titlebar-navigation-offset-y,0px)]" in TITLEBAR.read_text(
        encoding = "utf-8"
    )
    # translate-y is visual, so the mac-only margin is deliberately not in the sum.
    navigation = titlebar.split("export function DesktopTitlebarNavigation", 1)[1].split(
        "export function WindowTitlebar", 1
    )[0]
    assert "mt-1" not in navigation
    assert "mt-[var(--studio-titlebar-navigation-margin-top,0px)]" in navigation
    button = _titlebar_nav_button_px(titlebar)
    assert button is not None, "navigation button size no longer readable from buttonClass"
    blocks = _chrome_style_blocks(_ui_source(APP_PROVIDER))
    nudged = {
        name: values
        for name, values in blocks.items()
        if "--studio-titlebar-navigation-offset-y" in values
    }
    assert nudged, blocks.keys()
    for name, values in nudged.items():
        offset = _px(values["--studio-titlebar-navigation-offset-y"])
        titlebar = _px(values.get("--studio-desktop-titlebar-height"))
        assert offset is not None and offset > 0, (name, values)
        assert titlebar is not None, (name, values)
        assert offset + button <= titlebar, (name, offset, button, titlebar)
    # Read the condition, not its spelling: the panel must leave the a11y tree and go inert
    # on the same condition.
    hidden = attribute_expressions(primitive, "aria-hidden")
    inert = attribute_expressions(primitive, "inert")
    assert len(hidden) == 1 and len(inert) == 1, (hidden, inert)
    assert hidden == inert, (hidden, inert)
    # A peeked sidebar is on screen, so check aria-hidden over every input combination.
    inputs = ("hasPinMode", "pinned", "collapseToZero", "peeking")
    table = boolean_table(expand_bindings(primitive, hidden[0], stop = inputs), inputs)
    for combination, removed in table.items():
        has_pin_mode, is_pinned, collapses_to_zero, is_peeking = combination
        assert removed == (
            has_pin_mode and not is_pinned and collapses_to_zero and not is_peeking
        ), (combination, hidden[0])


_TITLEBAR_MIRROR = re.compile(
    r'set\(\s*"--studio-custom-titlebar-height",\s*usesCustomTitlebar\s*\?\s*'
    r'(?P<value>"[^"]*"|[A-Za-z_]\w*)\s*:\s*null\s*,?\s*\)'
)


def _mirrored_titlebar_heights(provider: str) -> set[str]:
    """The values the <html> mirror gives --studio-custom-titlebar-height for a custom titlebar.

    A literal is read as is; a local (fullscreen picks `customTop`) is read from its `const`."""
    m = _TITLEBAR_MIRROR.search(provider)
    if m is None:
        return set()
    value = m.group("value")
    if value.startswith('"'):
        return {value.strip('"')}
    decl = re.search(rf"const {re.escape(value)}\s*=\s*([^;]+);", provider)
    return set(re.findall(r'"([^"]*)"', decl.group(1))) if decl else set()


def test_the_titlebar_mirror_reader_follows_a_local():
    assert _mirrored_titlebar_heights(
        'set("--studio-custom-titlebar-height", usesCustomTitlebar ? "34px" : null);'
    ) == {"34px"}
    assert _mirrored_titlebar_heights(
        'const customTop = customTitlebarHidden ? "0px" : "34px";\n'
        'set("--studio-custom-titlebar-height", usesCustomTitlebar ? customTop : null);'
    ) == {"0px", "34px"}
    assert _mirrored_titlebar_heights('set("--studio-titlebar-height", "34px");') == set()


def test_fixed_sheets_start_below_the_custom_titlebar():
    provider = _window_chrome_source(APP_PROVIDER)
    sheet = _ui_source(SHEET)

    # Portalled sheets read the height off <html>, so the mirror has to stay, and give the 34px
    # titlebar band whenever the titlebar shows (fullscreen hides it, so 0px is allowed too).
    heights = _mirrored_titlebar_heights(provider)
    assert "34px" in heights, f"the <html> titlebar-height mirror is gone or changed: {heights}"
    assert heights <= {"34px", "0px"}, heights

    assert 'position === "fixed" ? VIEWPORT_TOP_EDGE : CONTAINED_TOP_EDGE' in sheet
    for side in ("left", "right", "top"):
        assert f"data-[side={side}]:top-[var(--studio-custom-titlebar-height,0px)]" in sheet
        assert f"data-[side={side}]:top-0" in sheet

    # Anchor both edges so the inset shrinks the sheet; h-full would push it past the viewport.
    for side in ("left", "right"):
        assert f"data-[side={side}]:bottom-0" in sheet
        assert f"data-[side={side}]:h-full" not in sheet

    # The shared class is the only sheet offset; a local one would double up.
    for portalled in (
        RESEARCH_ACTIVITY_PANEL,
        RESPONSE_DETAILS_SHEET,
    ):
        assert "studio-custom-titlebar-height" not in _ui_source(portalled)


def test_visible_mac_sidebar_header_is_a_drag_region():
    source = _ui_source(APP_SIDEBAR)
    header = source.split("<SidebarHeader", 1)[1].split("</SidebarHeader>", 1)[0]
    drag_region = "data-tauri-drag-region={usesNativeMacTitlebar || undefined}"

    assert drag_region in header
    assert header.index(drag_region) < header.index('"relative z-10 flex items-center')


def test_mac_chat_header_controls_share_the_titlebar_row():
    source = _ui_source(CHAT_PAGE)
    provider = _ui_source(APP_PROVIDER)

    assert "shouldUseNativeMacWindowTitlebar" not in source
    assert "[--studio-content-top-inset:var(--studio-mac-titlebar-height" not in source
    assert source.count("var(--studio-mac-traffic-light-inset") == 2
    blocks = _chrome_style_blocks(provider)
    padded = {
        name: values
        for name, values in blocks.items()
        if "--studio-chat-header-padding-top" in values
    }
    assert padded, blocks.keys()
    for name, values in padded.items():
        padding = _px(values["--studio-chat-header-padding-top"])
        header = _px(values.get("--studio-chat-header-height"))
        control = _px(values.get("--studio-chat-control-height"))
        assert padding is not None and padding > 0, (name, values)
        assert header is not None and control is not None, (name, values)
        assert padding + control <= header, (name, padding, control, header)
    assert "pt-[var(--studio-content-top-inset,0px)] lg:flex-row" in source
    assert "absolute top-[var(--studio-content-top-inset,0px)]" in source


def test_sidebar_draws_its_edge_unless_the_titlebar_outline_does():
    source = _ui_source(APP_SIDEBAR)
    inner = _ui_source(SIDEBAR_PRIMITIVE).split('data-slot="sidebar-inner"', 1)[1].split(">", 1)[0]

    assert "border-r" not in inner
    assert re.search(
        r'!\(usesCustomTitlebar && pinned\) &&\s*"\[&_\[data-sidebar=sidebar\]\]:border-r '
        r"\[&_\[data-sidebar=sidebar\]\]:border-sidebar-edge "
        r'dark:\[&_\[data-sidebar=sidebar\]\]:border-r-0"',
        source,
    )
    assert "top-[var(--studio-mac-titlebar-height,34px)]" not in source


def test_chat_sidebar_rows_are_compact_without_vertical_padding():
    sidebar_source = _ui_source(APP_SIDEBAR)
    block = sidebar_source.split("function renderChatSidebarItem", 1)[1]

    assert (
        '"sidebar-nav-btn h-[30px] cursor-pointer rounded-full py-0 pr-4 '
        'text-ui-14p5 leading-ui-19 tracking-nav font-medium"'
    ) in block
    assert 'isPinned && variant !== "project" && "gap-[8.5px]"' in block
    assert 'variant === "project" ? "pl-[39px]" : "pl-3"' in block


def _resolve_classes(source: str, expression: str, variant: str) -> str | None:
    """Every argument must resolve: ignoring unreadable ones hid a constant's classes from the check."""
    expression = expression.strip().rstrip(",").strip()
    if not expression or expression == "undefined":
        return ""
    literal = re.fullmatch(r'"([^"]*)"', expression)
    if literal:
        return literal.group(1)
    call = re.fullmatch(r"cn\((.*)\)", expression, re.S)
    if call:
        parts = []
        for argument in _cn_arguments(call.group(1)):
            piece = _resolve_classes(source, argument, variant)
            if piece is None:
                return None
            parts.append(piece)
        return " ".join(part for part in parts if part)
    branched = re.match(r'\s*variant\s*===\s*"(\w+)"\s*\?', expression, re.S)
    if branched:
        marks = _operators(expression[branched.end() :])
        pairing = next((at for at, token in marks if token == ":"), None)
        if pairing is None:
            return None
        rest = expression[branched.end() :]
        taken = rest[:pairing] if branched.group(1) == variant else rest[pairing + 1 :]
        return _resolve_classes(source, taken, variant)
    identifier = re.fullmatch(r"[A-Za-z_$][\w$]*", expression)
    if identifier:
        definition = re.search(rf"const {re.escape(expression)} =(.*?);\n", source, re.S)
        if not definition:
            return None
        return _resolve_classes(source, definition.group(1), variant)
    return None


def _spread_may_supply(tag: str, attribute: str = "className") -> bool:
    """With no explicit className, any spread may supply one; with one, only a later spread can
    override it."""
    spreads, depth = [], 0
    for index, char in enumerate(tag):
        if char == "{":
            if depth == 0 and re.match(r"\{\s*\.\.\.", tag[index:]):
                spreads.append(index)
            depth += 1
        elif char == "}":
            depth -= 1
    if not spreads:
        return False
    explicit = re.search(rf"(?:^|[\s{{]){re.escape(attribute)}=", tag)
    return explicit is None or max(spreads) > explicit.start()


def _button_classes(source: str, tag: str, variant: str) -> str | None:
    """The classes a `<button>` tag ends up with for `variant`, or None if unreadable."""
    if _spread_may_supply(tag):
        return None
    # A suffixed lookalike like `data-className=` is refused, not read as having no classes.
    lookalike = re.search(r"[\w-]className=", tag)
    assert not lookalike, (
        f"a button in renderChatSidebarItem carries {lookalike.group(0)!r} rather than a "
        f"className. It renders with none of the classes that string holds, and this guard "
        f"would otherwise read it as a button that simply has no classes: {tag!r}"
    )
    match = re.search(r"(?:^|[\s{])className=(\{.*?\}|\"[^\"]*\")", tag, re.S)
    if not match:
        return ""
    value = match.group(1).strip()
    if value.startswith('"'):
        return value.strip('"')
    return _resolve_classes(source, value[1:-1], variant)


# Spacing lengths are spelled `calc(<len> * var(--ui-space-scale, 1))`; resolve them back.
# Only --ui-space-scale: --ui-font-scale defaults to 0.9375, not 1.
_SCALED_LENGTH = re.compile(
    r"calc\(\s*(-?[\d.]+(?:px|rem|em))\s*\*\s*var\(\s*--ui-space-scale\s*,\s*1\s*\)\s*\)"
)

# Gains default to 1 here. Surfaces take the wash gain; borders, rings and outlines the
# edge gain; each resolves only under its own.
_SCALED_AMOUNT = re.compile(
    r"calc\(\s*([\d.]+%?)\s*\*\s*var\(\s*--contrast-(edge|wash)-gain\s*,\s*1\s*\)\s*\)"
)
_COLOUR_ROLE = re.compile(
    r"bg-|background(?:-color)?\s*:|border(?:-color)?\s*:"
    r"|border-|ring-|outline-|--tw-ring-color\s*:"
)


def _gain_owed_to(preceding: str) -> str | None:
    """The gain the colour written after *preceding* is entitled to, if that role is readable."""
    roles = _COLOUR_ROLE.findall(preceding[-200:])
    if not roles:
        return None
    return "wash" if roles[-1].startswith(("bg-", "background")) else "edge"


def _resolve_amount(source: str, match: "re.Match[str]") -> str:
    """A gain-scaled colour amount, read back only where the gain matches the colour's role."""
    if _gain_owed_to(source[: match.start()]) != match.group(2):
        return match.group(0)
    return match.group(1)


# Gain-scaled color-mix/rgb spellings read back as the opacity shorthand; without the
# gain they are not equivalent.
_MIXED_TOKEN = re.compile(
    r"\[color-mix\(in_oklab,\s*var\(--([\w-]+)\)_"
    r"calc\(([\d.]+)%\*var\(--contrast-(edge|wash)-gain,\s*1\)\)\s*,\s*transparent\)\]"
)
_WHITE_ALPHA = re.compile(
    r"\[rgb\(255_255_255_/_calc\(([\d.]+)\*var\(--contrast-(edge|wash)-gain,\s*1\)\)\)\]"
)


def _resolve_mix(source: str, match: "re.Match[str]") -> str:
    """A gain-scaled `color-mix`, read back as its shorthand under its own gain."""
    if _gain_owed_to(source[: match.start()]) != match.group(3):
        return match.group(0)
    amount = match.group(2)
    return f"{match.group(1)}/{amount[:-2] if amount.endswith('.0') else amount}"


def _resolve_white_alpha(source: str, match: "re.Match[str]") -> str:
    """A gain-scaled white lift, read back as its shorthand under its own gain."""
    if _gain_owed_to(source[: match.start()]) != match.group(2):
        return match.group(0)
    return f"white/[{match.group(1)}]"


def _at_default_scale(source: str) -> str:
    """*source* with every scale-wrapped length and gain-wrapped colour read back as itself."""
    resolved = _SCALED_LENGTH.sub(r"\1", source)
    resolved = _MIXED_TOKEN.sub(lambda m: _resolve_mix(resolved, m), resolved)
    resolved = _WHITE_ALPHA.sub(lambda m: _resolve_white_alpha(resolved, m), resolved)
    return _SCALED_AMOUNT.sub(lambda m: _resolve_amount(resolved, m), resolved)


RAIL_WIDTH = "@[50rem]:w-[min(var(--media-rail-width,408px),calc(100%-13rem))]"
# `_ui_source` reads a bare 408px identically, so the scale is pinned raw.
RAIL_WIDTH_SCALED = (
    "@[50rem]:w-[min(var(--media-rail-width,calc(408px*var(--ui-space-scale,1))),calc(100%-13rem))]"
)
HEADER_COLUMNS = "grid-cols-[minmax(0,var(--media-rail-width,408px))_minmax(13rem,1fr)]"
# Images and Video reserve a UI-scaled minimum (index.css `.media-header-layout`); Audio keeps 13rem.
MEDIA_MIN = "var(--media-header-min-width)"
IMAGE_RAIL_WIDTH = RAIL_WIDTH.replace("13rem", MEDIA_MIN)
IMAGE_RAIL_WIDTH_SCALED = RAIL_WIDTH_SCALED.replace("13rem", MEDIA_MIN)
IMAGE_HEADER_COLUMNS = HEADER_COLUMNS.replace("13rem", MEDIA_MIN)
MEDIA_HEADER_ACTIONS = FRONTEND / "components/media-header-actions.tsx"
# Since #15919 the preview column is pill | links, the links' column never narrower than the links.
MEDIA_HEADER_ROW = "grid h-full min-w-0 grid-cols-[minmax(0,1fr)_auto_minmax(max-content,1fr)]"


def _media_header_actions(header: str) -> str:
    """The children a page hands MediaHeaderActions, which places them in the row's third column."""
    opened = header.split("<MediaHeaderActions", 1)
    assert (
        len(opened) == 2
    ), "the media header no longer renders its links through MediaHeaderActions"
    children = opened[1].split("</MediaHeaderActions>", 1)
    assert len(children) == 2, "MediaHeaderActions is no longer closed inside the header"
    return children[0]


def _assert_media_header_row(header: str) -> str:
    """Create / Train centred in column 2, the links in column 3; returns the links."""
    assert MEDIA_HEADER_ROW in header
    assert "data-media-header-centre" in header
    assert "pointer-events-auto col-start-2 justify-self-center pt-" in header
    actions = _ui_source(MEDIA_HEADER_ACTIONS)
    # The slot is click-through like the band; only the links' own group takes clicks.
    assert "pointer-events-none col-start-3 row-start-1" in actions
    assert '"pointer-events-auto flex shrink-0 items-center' in actions
    return _media_header_actions(header)


def _ui_source(path) -> str:
    """Reads at the default UI scale, where the calc() length wrappers render as the fixed lengths."""
    return _at_default_scale(path.read_text(encoding = "utf-8"))


def _window_chrome_source(path) -> str:
    """Window chrome does not scale with UI font size, so it is read raw; a scale wrapper fails here."""
    return path.read_text(encoding = "utf-8")


def _spacing_rem(live_css: str) -> float | None:
    """Read from the theme's --spacing; None when declarations disagree, since the theme block decides."""
    stated = {match.group(1) for match in re.finditer(r"--spacing:\s*([\d.]+)rem\s*;", live_css)}
    return float(stated.pop()) / 1 if len(stated) == 1 else None


def _as_spacing_units(cls: str, spacing: float) -> str:
    """Converts pr-[Npx] and pr-[Nrem] to spacing units, leaving other values for the refusal check."""
    match = re.fullmatch(r"((?:\S*:)?pr)-\[(\d+(?:\.\d+)?)(px|rem)\]", cls)
    if not match:
        return cls
    prefix, amount, unit = match.group(1), float(match.group(2)), match.group(3)
    units = amount / 16 / spacing if unit == "px" else amount / spacing
    return f"{prefix}-{units:g}"


def _own_declarations(live_css: str, selector: str) -> str | None:
    """Brace-matched, since a lazy [^}]* stops at a nested rule's } and mixes its declarations in."""
    start = re.search(rf"{re.escape(selector)}\s*\{{", live_css)
    return None if not start else _declarations_at(live_css, start.end() - 1)


def _declarations_at(live_css: str, brace: str | int) -> str | None:
    """The body of the rule whose opening brace is at *brace*, minus any nested rule."""
    depth = 0
    for index in range(brace, len(live_css)):
        if live_css[index] == "{":
            depth += 1
        elif live_css[index] == "}":
            depth -= 1
            if depth == 0:
                return re.sub(r"[^{}]*\{[^{}]*\}", " ", live_css[brace + 1 : index])
    return None


def _modifier_rules(live_css: str) -> dict[str, str]:
    """Every `.sidebar-row-action.is-*` rule the stylesheet defines, as its own declarations."""
    rules: dict[str, str] = {}
    for match in re.finditer(r"\.sidebar-row-action\.(is-[\w-]+)\s*\{", live_css):
        body = _declarations_at(live_css, match.end() - 1)
        if body is None:
            continue
        # Joined, not replaced: CSS keeps earlier declarations a later rule does not restate.
        rules[match.group(1)] = f"{rules.get(match.group(1), '')}\n{body}"
    return rules


# Shorthands override the longhand they contain (`padding: 0 5rem` beats `pr-1.5`).
_SHORTHANDS = {
    "pr": (("padding",), ("p", "px", "pe")),
    "pl": (("padding",), ("p", "px", "ps")),
    "right": (("inset",), ("inset", "inset-x")),
}


def _sole_measure(body: str, utility: str, prop: str, spacing: float) -> float | None | str:
    """Refuses two readable values rather than picking one: specificity and emit order decide the winner."""
    properties, utilities = _SHORTHANDS[utility]
    shorthand = [
        name for name in properties if re.search(rf"(?<![\w-]){re.escape(name)}:", body)
    ] + [name for name in utilities if re.search(rf"(?<![\w-])@?{re.escape(name)}-\S", body)]
    if shorthand:
        # Unreadable rather than absent: the shorthand renders.
        return None
    values = _stated_units(body, utility, prop, spacing)
    if not values:
        return ""
    if len(values) > 1 or values[0] is None:
        return None
    return values[0]


def _stated_units(body: str, utility: str, prop: str, spacing: float) -> list[float | None]:
    """Every stated value, not the first, since CSS takes the last; None means unreadable, not unstated."""
    found: list[float | None] = []
    for match in re.finditer(rf"(?<![\w-]){re.escape(utility)}-(\S+?)(?=[\s;]|$)", body):
        raw = match.group(1)
        found.append(float(raw) if re.fullmatch(r"\d+(?:\.\d+)?", raw) else None)
    for match in re.finditer(rf"(?<![\w-]){re.escape(prop)}:\s*([^;]+);", body):
        value = match.group(1).strip()
        rem = re.fullmatch(r"([\d.]+)rem", value)
        px = re.fullmatch(r"([\d.]+)px", value)
        if rem:
            found.append(float(rem.group(1)) / spacing)
        elif px:
            found.append(float(px.group(1)) / 16 / spacing)
        elif value == "0":
            found.append(0.0)
        else:
            found.append(None)
    return found


def _base_row_action_offset(live_css: str, spacing: float) -> float | None:
    """Reads every right declaration in the rule, since a later `right:` overrides an earlier @apply."""
    body = _own_declarations(live_css, ".sidebar-row-action")
    if body is None:
        return None
    measure = _sole_measure(body, "right", "right", spacing)
    return None if measure == "" or not isinstance(measure, float) else measure


def _row_action_offsets(live_css: str, base: float, spacing: float) -> dict[str, float | None]:
    """Read from CSS, not a list, so an unknown modifier is refused; one with no edge inherits the base."""
    return {
        name: base
        if (measure := _sole_measure(body, "right", "right", spacing)) == ""
        else (measure if isinstance(measure, float) else None)
        for name, body in _modifier_rules(live_css).items()
    }


def _row_action_left_paddings(
    live_css: str, base: float, spacing: float
) -> dict[str, float | None]:
    """Left padding is inside the button, so it is part of what a tap hits; the pin sets it to zero."""
    return {
        name: base
        if (measure := _sole_measure(body, "pl", "padding-left", spacing)) == ""
        else (measure if isinstance(measure, float) else None)
        for name, body in _modifier_rules(live_css).items()
    }


def _row_action_paddings(live_css: str, base: float, spacing: float) -> dict[str, float | None]:
    """The base pr-1.5 is not universal: `.is-unpin-action` overrides it to 0.125rem for the pin."""
    return {
        name: base
        if (measure := _sole_measure(body, "pr", "padding-right", spacing)) == ""
        else (measure if isinstance(measure, float) else None)
        for name, body in _modifier_rules(live_css).items()
    }


def _labelled_actions(
    source: str,
    block: str,
    variant: str,
    offsets: dict[str, float | None],
    paddings: dict[str, float | None],
    left_paddings: dict[str, float | None],
    base_padding: float,
    base_left: float,
    base_offset: float,
    live_css: str,
) -> dict[int, tuple[str, float]]:
    """Per variant, since the pin sits in a variant gate while the options button renders on every row."""
    gates = []
    for match in re.finditer(r'\{\s*variant\s*===\s*"(\w+)"\s*&&\s*\(', block):
        depth = 0
        for index in range(match.end() - 1, len(block)):
            if block[index] == "(":
                depth += 1
            elif block[index] == ")":
                depth -= 1
                if depth == 0:
                    gates.append((match.group(1), match.start(), index))
                    break
    found = {}
    shared = []
    cursor = 0
    for tag in _opening_jsx_tags(block, "<button"):
        at = block.find(tag, cursor)
        cursor = at + 1 if at != -1 else cursor
        classes = _button_classes(source, tag, variant)
        assert classes is not None, (
            f"a button in renderChatSidebarItem carries classes this guard cannot read, so it "
            f"cannot tell whether it is a row action or how far it reaches: {tag!r}"
        )
        # Whole tokens: `sidebar-row-action-glyph` contains `sidebar-row-action`.
        worn = classes.split()
        if "sidebar-row-action" not in worn:
            continue
        owners = [name for name, start, stop in gates if start <= at <= stop]
        if owners and variant not in owners:
            continue
        # Keyed by position, not aria-label: actions may label themselves via aria-labelledby.
        labels = re.findall(r"aria-label=\{?([^\n]{0,60})", tag)
        name = labels[0] if labels else f"<unlabelled at {at}>"
        # Whole token: a renamed `sidebar-touch-reveal-*` would leave the action inert on touch.
        assert "sidebar-touch-reveal" in worn, (
            f"the {name} action on the {variant} row no longer carries sidebar-touch-reveal, "
            f"so it is invisible and inert on a coarse pointer however much room the row "
            f"reserves for it (#7276). It carries {worn}"
        )
        # An inline style outranks the class list and index.css the reach is computed from.
        escape = _escapes_the_model(tag)
        assert escape is None, (
            f"the {name} action {escape}, which outranks the classes and the CSS rules this "
            f"guard measures it by, so the reach it computes is not the reach that renders: "
            f"{tag!r}"
        )
        # The reach model reads only `right` and `padding-right`; any other horizontal positioning
        # (any variant, transforms, padding utilities) is refused.
        utility = [
            token
            for token in worn
            # `!right-*` and `md:!right-*` too.
            if re.fullmatch(rf"(?:\S*:)?!?right-\S+?!?|{_MOVES_HORIZONTALLY}", token)
            or re.fullmatch(r"(?:\S*:)?!?(?:p|px|pe|pr)-\S+", token)
        ]
        assert not utility, (
            f"the {name} action is positioned with {utility}, which this guard does not model: "
            f"it reads the row's action offsets from index.css, so state the offset there"
        )
        # Plain classes can carry a `right` rule too, so they are looked up in the stylesheet.
        named = {
            token.rpartition(":")[2].strip("!")
            for token in worn
            if re.fullmatch(r"(?:\S*:)?!?[a-z][\w-]*!?", token) and not token.startswith("is-")
        }
        moved_by = _classes_setting(
            live_css, named - _MODELLED_ACTION_CLASSES, _DECLARES_RIGHT_EDGE
        )
        assert not moved_by, (
            f"the {name} action carries {moved_by}, whose rules in index.css move its right "
            f"edge or change its padding. The reach below is computed from the base rule and "
            f"the is-* modifiers alone, so it would not describe where this action renders"
        )
        modifiers = [token for token in worn if token.startswith("is-")]
        unknown = [token for token in modifiers if token not in offsets]
        assert not unknown, (
            f"the {name} action carries {unknown}, which index.css does not define for "
            f".sidebar-row-action, so this guard cannot tell how far that action reaches"
        )
        # An unreadable `right` is not zero; refuse it.
        unreadable = [token for token in modifiers if offsets[token] is None]
        assert not unreadable, (
            f"the {name} action carries {unreadable}, whose right edge index.css states in a "
            f"spelling this guard cannot read. It reads a bare rem value, so state the offset "
            f"that way or teach this guard the other one"
        )
        if not owners:
            shared.append(name)
        # A modifier may override the padding (`is-unpin-action` does).
        stated = [token for token in modifiers if token in paddings]
        unreadable_padding = [token for token in stated if paddings[token] is None]
        assert not unreadable_padding, (
            f"the {name} action carries {unreadable_padding}, whose right padding index.css "
            f"states in a spelling this guard cannot read. It reads a bare rem value or an "
            f"@apply pr-N, so state it that way or teach this guard the other one"
        )
        # More than one modifier stating a padding is an order question; refused.
        assert len(stated) <= 1, (
            f"the {name} action carries {stated}, more than one of which sets a right "
            f"padding. Which one applies is a question of source order in index.css, and "
            f"this guard does not adjudicate it: state the padding on one modifier"
        )
        padding = paddings[stated[0]] if stated else base_padding
        # Left padding counts: the whole button box takes taps on a coarse pointer.
        stated_left = [token for token in modifiers if token in left_paddings]
        unreadable_left = [token for token in stated_left if left_paddings[token] is None]
        assert not unreadable_left, (
            f"the {name} action carries {unreadable_left}, whose left padding index.css states "
            f"in a spelling this guard cannot read, so how far the button reaches is unknown"
        )
        assert len(stated_left) <= 1, (
            f"the {name} action carries {stated_left}, more than one of which sets a left "
            f"padding, and which applies is a source-order question this does not adjudicate"
        )
        left = left_paddings[stated_left[0]] if stated_left else base_left
        # A modifier that states no edge leaves the base rule's in force.
        shift = max((offsets[token] for token in modifiers), default = base_offset)
        found[at] = (name, shift + padding + left)
    # Structural on purpose: matching the English "Chat options" breaks under translation.
    assert shared, (
        f"the {variant} row renders no ungated .sidebar-row-action: every action it has sits "
        f'inside a `variant === "..."` gate. The shared action is what the gutter on both '
        f"rows is sized for, so if it moved behind a gate say so here, and if it was removed "
        f"the reserved room should shrink with it (#7276)"
    )
    return found


def _opening_jsx_tags(source: str, marker: str) -> list[str]:
    """Depth is tracked, since a `>` inside an attribute expression does not end the tag."""
    tags, start = [], source.find(marker)
    while start != -1:
        depth = 0
        for index in range(start, len(source)):
            char = source[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
            elif char == ">" and depth == 0:
                tags.append(source[start : index + 1])
                break
        start = source.find(marker, start + 1)
    return tags


def _operators(text: str) -> list[tuple[int, str]]:
    """`?.` and `??` are skipped because they are not part of this grammar."""
    found, depth, quoted, index = [], 0, False, 0
    while index < len(text):
        char = text[index]
        if quoted:
            if char == '"':
                quoted = False
            index += 1
            continue
        if char == '"':
            quoted = True
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif depth == 0 and (text.startswith("&&", index) or text.startswith("||", index)):
            found.append((index, text[index : index + 2]))
            index += 2
            continue
        elif depth == 0 and char == "?" and text[index + 1 : index + 2] not in (".", "?"):
            found.append((index, "?"))
        elif depth == 0 and char == ":":
            found.append((index, ":"))
        index += 1
    return found


def _branches(argument: str) -> list[tuple[tuple[tuple[str, bool], ...], str]]:
    """Conditions are kept so arguments on the same expression are not combined into an impossible row."""
    text = argument.strip()
    marks = _operators(text)
    opened = next((index for index, (_, token) in enumerate(marks) if token == "?"), None)
    if opened is not None:
        nested, closed = 0, None
        for index in range(opened + 1, len(marks)):
            token = marks[index][1]
            if token == "?":
                nested += 1
            elif token == ":":
                if nested == 0:
                    closed = marks[index][0]
                    break
                nested -= 1
        assert closed is not None, f"unbalanced ternary in {argument!r}"
        condition = " ".join(text[: marks[opened][0]].split())
        taken = []
        for part, truth in (
            (text[marks[opened][0] + 1 : closed], True),
            (text[closed + 1 :], False),
        ):
            taken += [
                (((condition, truth),) + constraints, value)
                for constraints, value in _branches(part)
            ]
        return taken
    # `||` binds looser than `&&`, so it splits first; within one operator the last is outermost.
    short = [mark for mark in marks if mark[1] == "||"] or [
        mark for mark in marks if mark[1] == "&&"
    ]
    if short:
        cut, token = short[-1]
        head = " ".join(text[:cut].split())
        tail = text[cut + 2 :].strip()
        if token == "&&":
            return [(((head, True),), tail), (((head, False),), "undefined")]
        return [(((head, True),), head), (((head, False),), tail)]
    return [((), text)]


def _values_are_readable(argument: str) -> bool:
    """Only operands that can become the class string count; their guarding conditions may be anything."""
    return all(
        value.strip() in ("", "undefined") or re.fullmatch(r'"[^"]*"', value.strip())
        for _, value in _branches(argument)
    )


def _tokens(value: str) -> list[str]:
    """The classes a branch value contributes, in order. `undefined` contributes none."""
    value = value.strip()
    return value.strip('"').split() if re.fullmatch(r'"[^"]*"', value) else []


# Horizontal movers the reach model ignores. translate-y is vertical and used by the spinner.
_MOVES_HORIZONTALLY = (
    r"(?:\S*:)?(?:-?translate-x|-?translate-(?!y)|inset-x|inset|left|-?mr|-?me)-\S+"
    r"|(?:\S*:)?transform"
)


_MODELLED_ACTION_CLASSES = {"sidebar-row-action", "sidebar-row-action-glyph"}

_DECLARES_RIGHT_PADDING = (
    r"(?<![\w-])padding(?:-right|-inline-end)?:|@apply[^;]*(?<![\w-])!?(?:p|px|pe|pr)-"
)
_DECLARES_RIGHT_EDGE = (
    _DECLARES_RIGHT_PADDING
    + r"|(?<![\w-])(?:right|inset(?:-inline)?|left|transform|translate|margin(?:-right)?):"
    + r"|@apply[^;]*(?<![\w-])!?(?:right|inset|inset-x|left|-?mr|-?me|-?translate-x)-"
)


@functools.lru_cache(maxsize = 4)
def _css_rules(live_css: str) -> tuple[tuple[str, str], ...]:
    """Cached and shared, since re-scanning the stylesheet per class was too slow to run in tests."""
    rules = []
    for match in re.finditer(r"([^{}]*)\{", live_css):
        body = _declarations_at(live_css, match.end() - 1)
        if body is not None:
            rules.append((match.group(1), body))
    return tuple(rules)


def _classes_setting(live_css: str, classes: set[str], declares: str) -> list[str]:
    """Finds project classes that set the same property, since they override the utility the row reads."""
    offenders = []
    for name in sorted(classes):
        mentions = re.compile(rf"\.{re.escape(name)}(?![\w-])")
        for selectors, body in _css_rules(live_css):
            if not mentions.search(selectors):
                continue
            # The class must be in a selector's LAST compound: the element the rule targets.
            if not any(
                mentions.search(re.split(r"[\s>+~]+", one.strip())[-1])
                for one in selectors.split(",")
                if one.strip()
            ):
                continue
            if re.search(declares, body):
                offenders.append(name)
                break
    return offenders


def _escapes_the_model(tag: str) -> str | None:
    """Names why a tag's position cannot be read from its classes: an inline style or a spread."""
    if re.search(r"(?:^|[\s{])style=", tag):
        return "sets an inline style"
    if any(_spread_may_supply(tag, name) for name in ("className", "style")):
        return "takes a spread that may supply a className or a style"
    moved = re.search(_MOVES_HORIZONTALLY, tag)
    return f"is moved by {moved.group(0)!r}" if moved else None


def _touch_spinner_reach(block: str, spacing: float) -> tuple[str, float] | None:
    """The spinner must clear the title too, not just the actions, or the touch gutter is too narrow."""

    def branch_end(gate: re.Match) -> int | None:
        depth = 0
        for index in range(gate.end() - 1, len(block)):
            if block[index] == "(":
                depth += 1
            elif block[index] == ")":
                depth -= 1
                if depth == 0:
                    return index
        return None

    # The span gate that renders the spinner: the row also has span gates for its screen-reader labels.
    gate, end = None, None
    for found in re.finditer(r"\{\s*([A-Za-z_$][\w$]*)\s*\?\s*\(", block):
        if not re.match(r"\s*<span", block[found.end() :]):
            continue
        found_end = branch_end(found)
        if found_end is not None and "<Spinner" in block[found.end() : found_end]:
            gate, end = found, found_end
            break
    if gate is None:
        return None
    rendered = block[gate.end() : end]
    # An inline style or transform on the positioning span changes the reach without `right`.
    positioning = [tag for tag in _opening_jsx_tags(rendered, "<span") if "absolute" in tag]
    for tag in positioning + _opening_jsx_tags(rendered, "<Spinner"):
        if _escapes_the_model(tag):
            return None
    offsets = [
        float(match.group(1))
        for match in re.finditer(
            r"\[@media\(pointer:coarse\)\]:right-(\d+(?:\.\d+)?)(?![\w.-])", rendered
        )
    ]
    # Another width utility renders wider than `size-3.5`, so it makes the width unreadable.
    for tag in _opening_jsx_tags(rendered, "<Spinner"):
        if re.search(r"(?<![\w-])!?(?:w|min-w|max-w|basis)-\S", tag):
            return None
        if len(re.findall(r"(?<![\w-])size-\d", tag)) > 1:
            return None
    widths = [
        float(match.group(1))
        for match in re.finditer(
            r"<Spinner[^>]*?(?<![\w-])size-(\d+(?:\.\d+)?)(?![\w.-])", rendered, re.S
        )
    ]
    if len(offsets) != 1 or len(widths) != 1:
        return None
    # The gate's condition is returned so the caller correlates on it, not on a literal name.
    return gate.group(1), offsets[0] + widths[0]


def _rendered_class_lists(arguments: list[str]) -> list[list[str]]:
    """Combinations that would need one condition to be true and false at once are dropped, not checked."""
    return [classes for _, classes in _rendered_with_conditions(arguments)]


def _rendered_with_conditions(arguments: list[str]) -> list[tuple[dict[str, bool], list[str]]]:
    """Conditions tie each rendering to the row, so the spinner checks the gutter it is shown with."""
    lists: list[tuple[dict[str, bool], list[str]]] = [({}, [])]
    for argument in arguments:
        grown = []
        for constraints, classes in lists:
            for extra, value in _branches(argument):
                merged = dict(constraints)
                if any(merged.setdefault(name, truth) != truth for name, truth in extra):
                    continue
                grown.append((merged, classes + _tokens(value)))
        lists = grown
    return lists


def _cn_arguments(body: str) -> list[str]:
    """`body` split on top-level commas, ignoring those inside brackets or strings."""
    parts, depth, quoted, current = [], 0, False, []
    for char in body:
        if quoted:
            current.append(char)
            if char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    if current:
        parts.append("".join(current))
    return [part for part in parts if part.strip()]


def test_chat_sidebar_row_actions_visible_on_coarse_pointers():
    """unslothai/unsloth#7276: Recents chat kebab must be tappable on iPad."""
    sidebar_source = _ui_source(APP_SIDEBAR)
    css_source = _ui_source(INDEX_CSS)
    assert "renderChatSidebarItem" in sidebar_source
    block = sidebar_source.split("function renderChatSidebarItem", 1)[1].split("\n  function ", 1)[
        0
    ]
    # A nested function ends the split early; a truncated block must fail as a stale guard.
    assert len(block) > 2000, (
        f"renderChatSidebarItem now yields only {len(block)} characters, so this guard is "
        f"reading a fragment rather than the row. Widen the bound before trusting anything "
        f"it says about the row's classes"
    )
    # Per variant, the coarse-pointer gutter must be at least the hover gutter. Anything this
    # cannot read plainly is refused. Comments (incl. JSX `{/* */}`) are stripped first.
    applied = re.sub(r"\{?\s*/\*.*?\*/\s*\}?", " ", block, flags = re.S)
    applied = "\n".join(re.sub(r"(?<!:)//.*$", "", line) for line in applied.splitlines())
    builder = re.search(r"const buttonClass = cn\(", applied)
    assert builder, (
        "renderChatSidebarItem no longer builds its row classes in a `const buttonClass = "
        "cn(...)`, so this guard cannot tell which classes reach the row button"
    )
    depth, builder_end = 0, None
    for index in range(builder.end() - 1, len(applied)):
        if applied[index] == "(":
            depth += 1
        elif applied[index] == ")":
            depth -= 1
            if depth == 0:
                builder_end = index
                break
    assert builder_end is not None, "unbalanced `const buttonClass = cn(` in the sidebar"
    # The row also renders a pin, so buttonClass must reach the row button itself: if the button
    # went without it, padding checks would measure classes that reach nothing.
    carriers = [
        tag
        for tag in _opening_jsx_tags(applied, "<SidebarMenuButton")
        if re.search(r"(?:^|[\s{])className=\{buttonClass\}", tag)
    ]
    # Inline styles and spreads (anywhere) could override every pr-N gutter via `style`.
    escaped = [(tag, _escapes_the_model(tag)) for tag in carriers]
    offending = [(tag, why) for tag, why in escaped if why]
    assert not offending, (
        f"a row carrier {offending[0][1] if offending else ''}, which outranks the pr-N "
        f"gutters this guard compares, so the room it computes is not the room that renders: "
        f"{[tag for tag, _ in offending]!r}"
    )
    assert carriers, (
        "no <SidebarMenuButton> in renderChatSidebarItem receives className={buttonClass}, so "
        "the classes checked below do not reach the row button and say nothing about the row "
        "that renders"
    )
    # Only a spread AFTER className can override it; JSX applies attributes in order.
    spreading = [
        tag
        for tag in carriers
        if any(
            match.start() > re.search(r"(?:^|[\s{])className=\{buttonClass\}", tag).start()
            for match in re.finditer(r"\{\s*\.\.\.", tag)
        )
    ]
    assert not spreading, (
        f"the row button spreads props after className={{buttonClass}}, so whether those "
        f"classes survive depends on what the spread holds, which this guard cannot resolve: "
        f"{spreading!r}"
    )
    # Comments first: they hold commas that would split arguments.
    row_classes = "\n".join(
        re.sub(r"(?<!:)//.*$", "", line)
        for line in applied[builder.end() : builder_end].splitlines()
    )
    # Values must be literals or undefined: an identifier holding classes is invisible here.
    unresolved = [
        argument for argument in _cn_arguments(row_classes) if not _values_are_readable(argument)
    ]
    assert not unresolved, (
        f"buttonClass is built from values this guard cannot read: {unresolved}. A class "
        f"string held in an identifier can override the row's gutters without appearing "
        f"here, so keep the row's classes as literals"
    )

    # Padding is read per branch: a literal under a condition does not reach every row.
    live_css = _at_default_scale(re.sub(r"/\*.*?\*/", " ", css_source, flags = re.S))
    spacing = _spacing_rem(live_css)
    assert spacing is not None, (
        "index.css does not state one readable --spacing, so this guard cannot convert the "
        "pin's fixed rem offset and padding into the pr-N units the row's gutters are in, and "
        "the two sides of every comparison below would be in different scales"
    )
    # The open-menu / focused-action gutters key on the row's own later sibling,
    # `[&:has(~.sidebar-row-action...)]:pr-N`, instead of a `group-has-*/<variant>` class (a style
    # after a :has() restyles the whole thread). They carry no variant name, so read the variant
    # from the branch that renders them, `variant === "project"`, and name it the way the
    # group-scoped classes did, so every check below still knows which row it is reading.
    sibling_gutter = re.compile(r"\[&:has\(~\.sidebar-row-action[^\s]*\)\]:(pr-\d+(?:\.\d+)?)")

    def _named_variant(constraints: dict[str, bool], cls: str) -> str:
        match = sibling_gutter.fullmatch(cls)
        project = constraints.get('variant === "project"')
        if not match or project is None:
            return cls
        return f"has-sibling/{'project-chat-item' if project else 'recent-item'}:{match.group(1)}"

    rendered = [
        (
            constraints,
            [_as_spacing_units(_named_variant(constraints, cls), spacing) for cls in rendering],
        )
        for constraints, rendering in _rendered_with_conditions(_cn_arguments(row_classes))
    ]
    renderings = [classes for _, classes in rendered]
    every_class = [cls for rendering in renderings for cls in rendering]
    # `!` utilities anywhere in the builder are refused: `!pr-0` beats every gutter.
    marked = [
        cls for cls in every_class if re.fullmatch(r"(?:\S*:)?!p\w*-\S+|(?:\S*:)?p\w*-\S+!", cls)
    ]
    assert not marked, (
        f"buttonClass sets padding with an importance marker: {marked}. `!` beats an "
        f"ordinary utility written after it, so which gutter the row ends up with stops "
        f"being a question of order, and this guard will not adjudicate it"
    )
    shorthand = [cls for cls in every_class if re.fullmatch(r"(?:\S*:)?(?:p|px|pe)-\S+", cls)]
    assert not shorthand, (
        f"buttonClass sets padding with a shorthand that also moves the right edge: "
        f"{shorthand}. It overrides the pr-N gutters this guard compares, so state the "
        f"row's padding with pr-N alone"
    )
    arbitrary = [
        cls
        for cls in every_class
        if re.search(r"\[padding(?:-right)?:[^\]]*\]|(?<![\w-])p[rxe]?-\[[^\]]*\]", cls)
    ]
    assert not arbitrary, (
        f"buttonClass sets its right padding through an arbitrary value: {arbitrary}. This "
        f"guard compares pr-N gutters and will not work out how that interacts with them: "
        f"state the touch padding as a pr-N utility"
    )

    # `pr-px` replaces the checked gutter but is unnumbered, so every pr- must be numeric.
    unnumbered = [
        cls
        for cls in every_class
        if re.fullmatch(r"(?:\S*:)?pr-\S+", cls)
        and not re.fullmatch(r"(?:\S*:)?pr-\d+(?:\.\d+)?", cls)
    ]
    assert not unnumbered, (
        f"buttonClass states a right padding this guard cannot compare: {unnumbered}. It "
        f"still replaces the numeric gutters through tailwind-merge, so the comparison below "
        f"would go on reporting a value that no longer renders"
    )

    # Paddings under an unread qualifier would render while being invisible here.
    readable_padding = re.compile(
        r"pr-\d+(?:\.\d+)?"
        r"|\[@media\(pointer:coarse\)\]:pr-\d+(?:\.\d+)?"
        r"|[\w:\[\]().,=^-]*/(?:project-chat-item|recent-item):pr-\d+(?:\.\d+)?"
    )
    unqualified = sorted(
        {
            cls
            for cls in every_class
            if re.search(r"(?:^|:)pr-\d", cls) and not readable_padding.fullmatch(cls)
        }
    )
    assert not unqualified, (
        f"buttonClass states a right padding under a qualifier this guard does not read: "
        f"{unqualified}. It renders in the state that qualifier names, and the comparison "
        f"below reports the gutters it does read, so the row would be credited with padding "
        f"that state does not have"
    )

    coarse_prefix = r"\[@media\(pointer:coarse\)\]:"
    # A plain class whose rule sets a right padding would bypass the pr-N comparison.
    named = {
        token.rpartition(":")[2].strip("!")
        for token in every_class
        if re.fullmatch(r"(?:\S*:)?!?[a-z][\w-]*!?", token)
    }
    gutter_classes = _classes_setting(live_css, named, _DECLARES_RIGHT_PADDING)
    assert not gutter_classes, (
        f"the row carries {gutter_classes}, whose rules in index.css set a right padding of "
        f"their own. That is the gutter that renders, and the comparison below reads the pr-N "
        f"utilities instead, so it would credit the row with room it does not have"
    )

    # The spinner sits further in than the pin on touch, hence 78px rather than 64.
    spinner = _touch_spinner_reach(applied, spacing)
    assert spinner is not None, (
        "renderChatSidebarItem no longer states the working-row spinner's coarse offset and "
        "size in a form this guard can read, so it cannot tell how much room a working row "
        "has to reserve beyond its actions"
    )
    spinner_gate, spinner_reach = spinner
    # Correlated or refused: "not a working row" and "could not tell" must not merge.
    showing = [
        (constraints, rendering)
        for constraints, rendering in rendered
        if constraints.get(spinner_gate)
    ]
    assert showing, (
        f"no rendering of the row's classes is conditioned on {spinner_gate!r}, the same "
        f"condition that gates the spinner, so this guard cannot tell which rows show one "
        f"and would check the spinner's gutter on none of them"
    )
    for constraints, rendering in showing:
        touch = [
            float(match.group(1))
            for match in (
                re.fullmatch(coarse_prefix + r"pr-(\d+(?:\.\d+)?)", cls) for cls in rendering
            )
            if match
        ]
        plain = [
            float(match.group(1))
            for match in (re.fullmatch(r"pr-(\d+(?:\.\d+)?)", cls) for cls in rendering)
            if match
        ]
        reserved = touch[-1] if touch else (plain[-1] if plain else None)
        assert reserved is not None and reserved >= spinner_reach, (
            f"a working row reserves {reserved} on a coarse pointer, under the "
            f"{spinner_reach} its spinner reaches. The spinner is always visible there, so "
            f"it would sit over the title (#7276)"
        )

    variants = ("project-chat-item", "recent-item")
    # A rendering that claims no gutter cannot be identified, so it is refused, not skipped.
    for rendering in renderings:
        if not any(
            re.fullmatch(rf"\S*/{re.escape(name)}:pr-\d+(?:\.\d+)?", cls)
            for name in variants
            for cls in rendering
        ):
            raise AssertionError(
                f"buttonClass can render a row that states no action gutter for either "
                f"variant: {rendering}. The row's actions are always visible on touch, so a "
                f"row that reserves nothing puts them over the title (#7276). If this branch "
                f"really renders no action, give it a gutter of its own rather than leaving "
                f"it unidentifiable"
            )

    # Floor: both sides shrinking together would pass a relative check. Comments are stripped
    # so an old commented-out rule is not the one found.
    glyph_rule = _own_declarations(live_css, ".sidebar-row-action-glyph")
    assert glyph_rule is not None, (
        "index.css no longer has a .sidebar-row-action-glyph rule, so this guard cannot tell "
        "how much room one action needs"
    )
    # Only `size-*` and `width` are read, so any other width route is refused.
    other_width = re.search(
        r"(?<![\w-])(?:min-width|max-width|inline-size|block-size):"
        r"|@apply[^;]*(?<![\w-])(?:w|min-w|max-w|basis)-",
        glyph_rule,
    )
    assert not other_width, (
        f"the glyph's rule sets its width through {other_width.group(0)!r} as well as the "
        f"size this guard reads, so the box that renders is wider than the one it measures"
    )
    # Per rendered glyph too: an instance-level `min-w-20` would be wider than credited.
    for tag in _opening_jsx_tags(applied, "<span"):
        if not re.search(r"(?<![\w-])sidebar-row-action-glyph(?![\w-])", tag):
            continue
        escape = _escapes_the_model(tag)
        assert escape is None, (
            f"a row action's glyph {escape}, so the box that renders is not the one the floor "
            f"below is measured from: {tag!r}"
        )
        widened = re.findall(r"(?<![\w-])!?(?:w|min-w|max-w|basis|size)-\S+", tag)
        assert not widened, (
            f"a row action's glyph sets its own width with {widened}, overriding the shared "
            f"rule this guard measures, so that action reaches further than the floor says"
        )

    sizes = _stated_units(glyph_rule, "size", "width", spacing)
    assert len(sizes) == 1 and sizes[0] is not None, (
        f"the glyph's size is not one value this guard can read: {sizes}. A second one later "
        f"in the rule is what renders, and every floor below would go on being measured from "
        f"the first, so state it once in a spelling this reads"
    )
    glyph_size = sizes[0]
    # Actions are absolutely positioned, so reserve the furthest reach: offset + pr + size.
    base_rule = _own_declarations(live_css, ".sidebar-row-action")
    assert base_rule is not None, (
        "index.css no longer has a .sidebar-row-action rule, so this guard cannot tell where "
        "inside its container the glyph sits"
    )
    # Through _sole_measure so the shorthand refusal applies here too.
    base_padding = _sole_measure(base_rule, "pr", "padding-right", spacing)
    assert isinstance(base_padding, float), (
        f"the base action's right padding is not one value this guard can read "
        f"({base_padding!r}). A later declaration, or a shorthand that contains it, is what "
        f"renders, and the shared action would reach further into the title while the floor "
        f"stayed put"
    )
    inner_padding = base_padding
    # `pl` is part of the reach: the touch-revealed button takes taps on its padding too.
    base_left_measure = _sole_measure(base_rule, "pl", "padding-left", spacing)
    assert isinstance(base_left_measure, float), (
        f"the base action's left padding is not one value this guard can read "
        f"({base_left_measure!r}). It sits inside the button, so a tap lands on it, and the "
        f"reach below cannot be computed without it"
    )
    base_left = base_left_measure
    base_offset = _base_row_action_offset(live_css, spacing)
    assert base_offset is not None, (
        "index.css no longer states a right edge for .sidebar-row-action in a spelling this "
        "guard can read. Every action's position is measured from it, so reading it as flush "
        "would understate every reach below by however far the base rule moves them"
    )
    offsets = _row_action_offsets(live_css, base_offset, spacing)
    actions = {
        name: _labelled_actions(
            sidebar_source,
            applied,
            name,
            offsets,
            _row_action_paddings(live_css, inner_padding, spacing),
            _row_action_left_paddings(live_css, base_left, spacing),
            inner_padding,
            base_left,
            base_offset,
            live_css,
        )
        for name in ("project", "recent")
    }
    assert all(actions.values()), (
        f"no labelled row action left for one of the variants, so this guard cannot tell how "
        f"much room that row has to reserve: "
        f"{ {name: len(found) for name, found in actions.items()} }"
    )
    reach = {
        name: max(edge + glyph_size for _, edge in found.values())
        for name, found in actions.items()
    }
    floors = {"project-chat-item": reach["project"], "recent-item": reach["recent"]}

    for variant in variants:
        # Hover, open menu and focus gutters all count: touch is permanently in those states.
        qualified = re.compile(rf"\S*/{re.escape(variant)}:pr-(\d+(?:\.\d+)?)$")
        assert any(qualified.fullmatch(cls) for cls in every_class), (
            f"no {variant} row left that widens its padding to make room for the action, so "
            f"this guard can no longer tell whether the touch case is covered"
        )
        for rendering in renderings:
            claimed = [
                float(match.group(1))
                for match in (qualified.fullmatch(cls) for cls in rendering)
                if match
            ]
            if not claimed:
                continue
            touch = [
                float(match.group(1))
                for match in (
                    re.fullmatch(coarse_prefix + r"pr-(\d+(?:\.\d+)?)", cls) for cls in rendering
                )
                if match
            ]
            plain = [
                float(match.group(1))
                for match in (re.fullmatch(r"pr-(\d+(?:\.\d+)?)", cls) for cls in rendering)
                if match
            ]
            # Coarse-pointer utilities outrank unqualified ones regardless of order.
            reserved = touch[-1] if touch else (plain[-1] if plain else None)
            needed = max(claimed)
            # EVERY claimed state must hold at least the floor, not just the largest.
            assert min(claimed) >= floors[variant], (
                f"a {variant} row states an action gutter of {min(claimed)} among {claimed}, "
                f"under the {floors[variant]} its furthest action reaches. The state that "
                f"claims it reserves nothing, whatever the others claim, and the action is "
                f"visible in it (#7276)"
            )
            assert needed >= floors[variant], (
                f"a {variant} row states its action gutter as {claimed}, under the "
                f"{floors[variant]} that its furthest action reaches "
                f"at .sidebar-row-action-glyph's size. Nothing then reserves room for actions "
                f"that still have their width, and the comparison below is satisfied by two "
                f"equally small numbers, which is the overlap this test exists to catch "
                f"rather than a row that has been fixed (#7276)"
            )
            assert reserved is not None and reserved >= needed, (
                f"a {variant} row reserves less room on a coarse pointer than it says its "
                f"action needs: {reserved} against {needed}, on the row that renders as "
                f"{rendering}. The action is always visible on touch, so it needs at least "
                f"the room the hover, open-menu and focus cases already say it needs, or it "
                f"sits over the title (#7276)"
            )
    assert "sidebar-touch-reveal" in block
    # Coarse-pointer visibility must come after .sidebar-row-action { opacity-0 }.
    coarse_idx = css_source.index("@media (pointer: coarse)")
    base_idx = css_source.index(".sidebar-row-action {")
    assert coarse_idx > base_idx
    coarse_block = css_source[coarse_idx : coarse_idx + 280]
    assert "sidebar-touch-reveal" in coarse_block
    assert "opacity-100" in coarse_block
    assert "pointer-events-auto" in coarse_block
    # Must not reveal every sidebar-row-action (project/run/nav rows lack padding).
    assert ".sidebar-row-action {\n\t\t\t@apply opacity-100" not in coarse_block
    assert ".sidebar-row-action.sidebar-touch-reveal" in coarse_block


def test_media_pages_clear_the_custom_titlebar():
    """The chat-style layout gives the media pages no outer inset, so each applies its own."""
    root = _ui_source(ROOT_ROUTE)

    assert re.search(
        r"const isChatLike =\s*isChatRoute \|\| isImagesRoute \|\| isVideoRoute \|\| isAudioRoute;",
        root,
    )
    for page in (IMAGES_PAGE, VIDEO_PAGE):
        shell = _ui_source(page).split('"diffusion-surface', 1)[1].split(">", 1)[0]
        assert "pt-[var(--studio-content-top-inset,0px)]" in shell, page.name


def test_image_page_structural_panes_share_the_container_breakpoint():
    source = _ui_source(IMAGES_PAGE)
    shell = source.split('className="diffusion-surface', 1)[1].split(">", 1)[0]
    section = source.split("Settings column + preview canvas", 1)[1]

    assert "@container" in shell
    assert "@[50rem]:flex-row @[50rem]:overflow-hidden" in section
    # Clamped so the canvas keeps the minimum its header column reserves.
    assert IMAGE_RAIL_WIDTH in section
    assert IMAGE_RAIL_WIDTH_SCALED in IMAGES_PAGE.read_text(
        encoding = "utf-8"
    ), "the rail stopped scaling"
    assert "md:flex-row" not in section
    # pb-6 is only correct while the -action fade dissolves the last control into the footer.
    assert "panel-scroll-fade-action" in section
    assert "gap-4 px-10 max-sm:px-5 pt-9 pb-6 @[50rem]:overflow-y-auto" in section
    assert "p-6 px-10 @[50rem]:pt-[60px]" in section
    assert "border-t border-foreground/10 px-10 max-sm:px-5 py-3" in section


def test_audio_page_matches_the_image_rail_header_and_action_footer():
    source = _ui_source(AUDIO_PAGE)
    before, marker, after = source.partition(f"{_BAR_HEIGHT} shrink-0")
    assert marker
    header_opening = before.rsplit('<div className="', 1)[1] + marker + after.split(">", 1)[0]
    header = header_opening + after.split("Below 50rem", 1)[0]
    layout = source.split("Below 50rem", 1)[1]

    assert HEADER_COLUMNS in header_opening
    assert "pointer-events-none" in header_opening
    assert "relative" in header_opening
    assert "z-40" in header_opening
    assert "@[50rem]:border-r @[50rem]:border-border/60" in header
    # The media model picker shares Chat's control height (scaled in index.css), see _MEDIA_PICKER_CLASS.
    assert _MEDIA_PICKER_CLASS in header
    # No label override: the trigger reads exactly like Chat's.
    assert "triggerLabelClassName" not in header
    links = _assert_media_header_row(header)
    assert "<LibraryPageLink" in links
    assert "absolute" not in header.split("<PillTabs", 1)[0]

    assert "@[50rem]:flex-row @[50rem]:overflow-hidden" in layout
    assert RAIL_WIDTH in layout
    assert RAIL_WIDTH_SCALED in AUDIO_PAGE.read_text(encoding = "utf-8"), "the rail stopped scaling"
    assert "@[50rem]:border-r @[50rem]:border-b-0" in layout
    assert "gap-4 px-10 max-sm:px-5 pt-9 pb-6 @[50rem]:overflow-y-auto" in layout
    assert 'mode === "speak"' in layout
    assert '"panel-scroll-fade-action"' in layout
    assert '"panel-scroll-fade"' in layout
    assert "relative z-10 flex shrink-0 justify-center px-10 pt-3 pb-5 max-sm:px-5" in layout
    assert "btn-float-action" not in layout
    assert "absolute inset-x-0 bottom-0" not in layout
    assert layout.count("px-10 pt-7 pb-6 max-sm:px-5") == 2


TRAIN_SCROLLER_LAYOUT = (
    "flex",
    "min-h-0",
    "w-full",
    "min-w-0",
    "flex-1",
    "flex-col",
    "overflow-y-auto",
    "overflow-x-hidden",
    "@[50rem]:flex-row",
    "@[50rem]:overflow-hidden",
)


def test_image_train_rail_matches_create_and_header():
    source = _ui_source(DIFFUSION_TRAIN_PANEL)
    layout = source.split("overflow-x-hidden: an unset overflow-x", 1)[1]

    assert "@[50rem]:flex-row @[50rem]:overflow-hidden" in layout
    # The Train clamp adds back the scroller's right padding; both must be the same spacing step.
    # Canonical Tailwind v4 steps only: `8.0` or `08` emit no pr- rule.
    step = r"(?:0|[1-9]\d*)(?:\.(?:25|5|75))?"
    rail = re.search(
        r"(?<=[\s\"])pl-10 max-sm:pl-5 @\[50rem\]:w-\[min\(var\(--media-rail-width,408px\),"
        rf"calc\(100%-var\(--media-header-min-width,13rem\)\+--spacing\(({step})\)\)\)\](?=[\s\"])",
        layout,
    )
    assert rail, "the Train rail no longer uses the Create rail's width variable and clamp"
    classes = re.search(r'className="([^"]*overflow-y-auto overflow-x-hidden[^"]*)"', layout)
    assert classes, "the Train scroller moved; the rail clamp depends on its padding"
    # No other attribute may set padding the class list does not show.
    opening = layout[layout.rfind("<", 0, classes.start()) : classes.start()]
    assert re.fullmatch(r"<div\s+", opening) and re.match(r"\s*>", layout[classes.end() :]), (
        "the Train scroller's opening tag carries more than its className, which could override "
        "the right padding the rail clamp adds back"
    )
    # Every other scroller class is pinned: anything re-boxing it changes what 100% measures.
    tokens = classes.group(1).split()
    below = [t for t in tokens if re.fullmatch(rf"pr-{step}", t)]
    at_rail = [t for t in tokens if re.fullmatch(rf"sm:pr-{step}", t)]
    rest = sorted(t for t in tokens if t not in below and t not in at_rail)
    assert len(below) == 1 and rest == sorted(TRAIN_SCROLLER_LAYOUT), (
        f"the Train scroller's classes changed ({classes.group(1)}); the rail clamp adds back only "
        f"its sm: right padding, so re-check the clamp before updating TRAIN_SCROLLER_LAYOUT"
    )
    assert len(at_rail) == 1, f"expected one sm: right padding on the Train scroller, got {at_rail}"
    assert rail.group(1) == at_rail[0].removeprefix("sm:pr-"), (
        f"the Train rail adds back --spacing({rail.group(1)}) but its scroller pads "
        f"{at_rail[0]}, so the divider no longer lines up with Create's"
    )
    assert "@[50rem]:border-r @[50rem]:border-b-0" in layout
    assert "@container hover-scrollbar" in layout
    assert "@[50rem]:pt-[42px]" in layout
    assert "md:w-[416px]" not in layout


def test_compact_media_link_keeps_accessible_name_and_truncation():
    source = _ui_source(MEDIA_PAGE_LINK)
    # Two variants since #15520: the header icon button (`iconOnly`) and the labelled link.
    buttons = [part.split("</button>", 1)[0] for part in source.split("<button")[1:]]
    assert len(buttons) == 2, "expected the icon button and the labelled link"
    for button in buttons:
        assert "aria-label={label}" in button

    labelled = [button for button in buttons if "labelClassName" in button]
    assert len(labelled) == 1
    assert 'cn("min-w-0 truncate", labelClassName)' in labelled[0]
    assert "arrowClassName" in labelled[0]

    # The icon button's own label (`iconArrow`, the sibling media page) truncates and only
    # shows on a wide header, which the header used to pass in as labelClassName.
    icon_button = next(button for button in buttons if button is not labelled[0])
    icon_label = icon_button.split("{iconArrow && (", 1)[1]
    assert "min-w-0 truncate" in icon_label
    assert "hidden" in icon_label and "@[50rem]:inline" in icon_label
    sibling = source.split("export function SiblingMediaPageLink", 1)[1]
    assert "iconArrow={true}" in sibling


def test_media_page_link_tooltip_drops_below_titlebar_controls():
    """unslothai/unsloth#10226: Images/Video park this link in the top-right header beside
    Windows controls; a top tooltip blocks minimize/maximize/close."""
    source = _ui_source(MEDIA_PAGE_LINK)
    tooltip = source.split("<TooltipContent", 1)[1].split("</TooltipContent>", 1)[0]

    assert 'side="bottom"' in tooltip
    assert "sideOffset={6}" in tooltip


def test_media_page_headers_out_stack_the_mac_drag_region():
    """macOS insets the media pages 0px, so their 44px header overlaps the navbar's 34px drag
    strip: the band must out-stack it yet stay click-through (controls click, gaps drag)."""
    navbar = _ui_source(NAVBAR)

    # The strip to beat: same z-40, but earlier in DOM order.
    assert f"pointer-events-none absolute inset-x-0 top-0 z-40 {_BAR_HEIGHT}" in navbar
    assert "data-tauri-drag-region" in navbar

    for page, band_end, min_groups in (
        (IMAGES_PAGE, "MediaPageLink", 3),
        (VIDEO_PAGE, "MediaPageLink", 2),
        (AUDIO_PAGE, "PillTabs", 2),
    ):
        source = _ui_source(page)
        # Matched on size alone: Images uses a grid and Video a flex row.
        before, marker, band = source.partition(f"{_BAR_HEIGHT} shrink-0")
        assert marker, page.name
        opening = before.rsplit('<div className="', 1)[1]
        for token in ("pointer-events-none", "relative", "z-40"):
            assert token in opening, (page.name, token)

        band = band.split(band_end, 1)[0]
        groups = re.findall(r'"([^"]*pointer-events-auto[^"]*)"', band)
        if "<MediaHeaderActions" in band:
            # The links' clickable group is drawn by the component, inside its click-through slot.
            groups += re.findall(
                r'"([^"]*pointer-events-auto[^"]*)"', _ui_source(MEDIA_HEADER_ACTIONS)
            )
        assert len(groups) >= min_groups, (page.name, groups)


def test_images_header_tracks_preview_and_preserves_titlebar_controls():
    source = _ui_source(IMAGES_PAGE)
    before, marker, after = source.partition(f"{_BAR_HEIGHT} shrink-0")
    assert marker
    opening = before.rsplit("<div", 1)[1] + marker + after.split(">", 1)[0]
    header = (
        opening + after.split('      {pageMode === "train" ? (\n        <DiffusionTrainPanel', 1)[0]
    )

    assert "const { isMobile, pinned } = useSidebar();" in source
    assert IMAGE_HEADER_COLUMNS in opening
    assert "@[50rem]:border-r" in header
    assert "isMobile" in header and "pl-12" in header
    assert "!pinned && isTauri" in header
    assert "pl-[var(--studio-collapsed-chat-controls-inset,0.75rem)]" in header
    # The media model picker shares Chat's control height (scaled in index.css), see _MEDIA_PICKER_CLASS.
    assert _MEDIA_PICKER_CLASS in header
    # No label override: the trigger reads exactly like Chat's.
    assert "triggerLabelClassName" not in header
    links = _assert_media_header_row(header)
    # Header icon buttons since #15520; the sibling link hides its name on a narrow header
    # itself (checked in test_compact_media_link_keeps_accessible_name_and_truncation).
    assert '<LibraryPageLink tab="images" iconOnly={true} />' in links
    assert '<SiblingMediaPageLink to="/video" />' in links
    assert "absolute" not in header.split("<PillTabs", 1)[0]


def test_a_stopped_repair_update_is_recorded_as_canceled_not_failed():
    """unslothai/unsloth#7793: the support report prints final_status verbatim, so a
    user quitting mid-update must not read as a failed repair."""
    source = _ui_source(TAURI_COMMANDS)
    stopped_arm = source.split("if msg == update::UPDATE_STOPPED", 1)[1].split(
        "return Err(msg);", 1
    )[0]
    # The call's argument, so the surrounding comment cannot satisfy this.
    call = stopped_arm.split("finish_repair_group(", 1)[1].split(");", 1)[0]
    assert '"canceled"' in call
    assert '"failed"' not in call


# _ui_source hides whether a length still scales, so scaling is asserted per variant (h-[...] and
# hover:h-[...] differ); Images, Audio and Video match Chat's picker inset and height.
_MEDIA_PICKER_CLASS = (
    'className="ml-1.5 max-w-full overflow-hidden !pl-2.5 !pr-1.5 '
    '!h-[var(--studio-chat-control-height,34px)]"'
)

# The top bar's height on every page; test_the_top_bar_height_follows_the_ui_scale checks the token.
_BAR_HEIGHT = "h-[var(--studio-chat-header-height,48px)]"

_LENGTHS_THAT_MUST_KEEP_THE_SCALE = (
    (IMAGES_PAGE, "@[50rem]:", "pt", "60px", 1),
    (DIFFUSION_TRAIN_PANEL, "@[50rem]:", "pt", "42px", 1),
    (DIFFUSION_TRAIN_PANEL, "", "pt", "42px", 1),
    (APP_SIDEBAR, "", "h", "30px", 7),
    (APP_SIDEBAR, "", "min-h", "30px", 1),
    (APP_SIDEBAR, "", "gap", "8.5px", 6),
    (APP_SIDEBAR, "", "pl", "39px", 1),
    # The 34px pill controls in the media headers are checked in all three spellings, since a
    # control left fixed would not scale with the band and would crowd its label.
    (IMAGES_PAGE, "", "h", "34px", 1),
    (IMAGES_PAGE, "[&>button]:", "h", "34px", 1),
    (AUDIO_PAGE, "!", "h", "34px", 0),
    (AUDIO_PAGE, "", "h", "34px", 1),
    (AUDIO_PAGE, "[&>button]:", "h", "34px", 1),
    (CHAT_PAGE, "!", "size", "30px", 1),
    (CHAT_PAGE, "", "size", "30px", 2),
    (CHAT_HEADER_MENU, "", "size", "30px", 2),
    (BROWSER_TOGGLE, "", "size", "30px", 1),
)

# `:` is not a word character, so `\b` would let `hover:h-[...]` answer for `h-[...]`.
_CLASS_STARTS = r"(?:(?<=[\s\"'`])|^)"
# A trailing `:broken` makes a different candidate Tailwind emits nothing for.
_CLASS_ENDS = r"(?=[\s\"'`]|$)"


# `_MIXED_TOKEN` cannot tell a gain-scaled colour from a bare one, so the gain is stated here.
_COLOURS_THAT_MUST_KEEP_THEIR_GAIN = ((IMAGES_PAGE, "border", "--foreground", "10", "edge", 1),)


# The pin's `right` and `padding-right` must keep the scale wrapper; read by property, not
# pinned to a length.
_PIN_SELECTOR = ".sidebar-row-action.is-unpin-action"
_CSS_DECLARATIONS_THAT_MUST_KEEP_THE_SCALE = ("right", "padding-right")


def _css_rule_body(source: str, selector: str) -> str:
    """The declarations of the one top-level `selector { ... }` rule, nested braces included."""
    starts = [m.end() for m in re.finditer(rf"(?<![\w.-]){re.escape(selector)}\s*\{{", source)]
    assert len(starts) == 1, f"index.css states `{selector} {{` {len(starts)} times, not once"
    depth, i = 1, starts[0]
    while depth:
        depth += {"{": 1, "}": -1}.get(source[i], 0)
        i += 1
    return source[starts[0] : i - 1]


def _declared_values(body: str, prop: str) -> list[str]:
    """Values of `prop` declared directly in a rule body, ignoring comments and nested rules."""
    body = re.sub(r"/\*.*?\*/", "", body, flags = re.S)
    while True:
        nested = re.sub(r"\{[^{}]*\}", "", body)
        if nested == body:
            break
        body = nested
    return re.findall(rf"(?<![\w-]){re.escape(prop)}:\s*([^;]+);", body)


# Every per-chrome declaration is checked: `_ui_source` hides a bare 44px header.
_CHAT_GEOMETRY_THAT_MUST_KEEP_THE_SCALE = (
    "--studio-chat-header-height",
    "--studio-chat-header-padding-top",
    "--studio-chat-control-height",
)


def test_every_platform_chat_header_geometry_still_follows_the_ui_scale():
    source = APP_PROVIDER.read_text(encoding = "utf-8")
    blocks = dict(re.findall(r"const (\w+_CHROME_STYLE) = \{(.*?)\n\}", source, re.S))
    assert len(blocks) >= 2, f"the provider states {sorted(blocks)}, so a chrome has gone missing"
    # Per block: the chromes are alternatives, so a global search lets one answer for another.
    for chrome, body in blocks.items():
        for name in _CHAT_GEOMETRY_THAT_MUST_KEEP_THE_SCALE:
            stated = re.findall(rf'"{re.escape(name)}":\s*"([^"]+)"', body)
            assert stated, f"{chrome} no longer states {name}"
            for value in stated:
                assert re.fullmatch(
                    r"calc\(\s*[\d.]+px\s*\*\s*var\(\s*--ui-space-scale\s*,\s*1\s*\)\s*\)",
                    value,
                ), f"{chrome} states {name} as {value!r}, which stays put while the row grows"


def test_the_sidebar_action_geometry_still_follows_the_ui_scale():
    body = _css_rule_body(INDEX_CSS.read_text(encoding = "utf-8"), _PIN_SELECTOR)
    for prop in _CSS_DECLARATIONS_THAT_MUST_KEEP_THE_SCALE:
        values = _declared_values(body, prop)
        assert (
            len(values) == 1
        ), f"`{_PIN_SELECTOR}` declares `{prop}` {len(values)} times, not once"
        assert re.fullmatch(
            r"calc\(\s*[\d.]+rem\s*\*\s*var\(\s*--ui-space-scale\s*,\s*1\s*\)\s*\)",
            values[0].strip(),
        ), f"`{_PIN_SELECTOR}` states `{prop}: {values[0].strip()}`, which stays put while the gutter scales"


def test_the_colours_these_contracts_read_still_carry_their_gain():
    for path, utility, colour, amount, gain, expected in _COLOURS_THAT_MUST_KEEP_THEIR_GAIN:
        source = path.read_text(encoding = "utf-8")
        scaled = (
            f"{utility}-[color-mix(in_oklab,var({colour})_"
            f"calc({amount}%*var(--contrast-{gain}-gain,1)),transparent)]"
        )
        found = len(re.findall(_CLASS_STARTS + re.escape(scaled) + _CLASS_ENDS, source))
        assert found == expected, (
            f"{path.name} states {found} gain-scaled {utility} {colour} at {amount}%, "
            f"not {expected}"
        )
        bare = f"{utility}-{colour.removeprefix('--')}/{amount}"
        assert not re.search(
            _CLASS_STARTS + re.escape(bare) + _CLASS_ENDS, source
        ), f"{path.name} has a bare {bare}, which stops following the contrast setting"


def test_the_lengths_these_contracts_measure_still_follow_the_ui_scale():
    for path, variant, utility, length, expected in _LENGTHS_THAT_MUST_KEEP_THE_SCALE:
        source = path.read_text(encoding = "utf-8")
        named = f"{variant}{utility}-{length}"
        scaled = len(
            re.findall(
                _CLASS_STARTS
                + re.escape(f"{variant}{utility}-[calc({length}*var(--ui-space-scale,1))]")
                + _CLASS_ENDS,
                source,
            )
        )
        # One more scaled control is fine; the check below refuses a fixed one.
        assert scaled >= expected, f"{path.name} states {scaled} scaled {named}, not {expected}"
        assert not re.search(
            _CLASS_STARTS + re.escape(f"{variant}{utility}-[{length}]") + _CLASS_ENDS, source
        ), f"{path.name} has a bare {named}, which stays put while its text grows"


def test_the_top_bar_height_follows_the_ui_scale():
    """Every page takes the bar's height from one token, which has to be set and scaled on web, Mac and custom chrome."""
    scaled = r"calc\(\d+px \* var\(--ui-space-scale, 1\)\)"
    css = INDEX_CSS.read_text(encoding = "utf-8")
    web = re.search(r"--studio-chat-header-height:\s*([^;]+);", css)
    assert web and re.fullmatch(scaled, web.group(1)), web
    provider = APP_PROVIDER.read_text(encoding = "utf-8")
    for chrome in ("MAC_NATIVE_CHROME_STYLE", "CUSTOM_CHROME_STYLE"):
        body = provider.split(f"const {chrome} = {{", 1)[1].split("} as CSSProperties", 1)[0]
        stated = re.findall(r'"--studio-chat-header-height":\s*"([^"]+)"', body)
        assert len(stated) == 1 and re.fullmatch(scaled, stated[0]), (chrome, stated)
    for page in (NAVBAR, IMAGES_PAGE, AUDIO_PAGE, VIDEO_PAGE, CHAT_PAGE, API_PAGE):
        source = page.read_text(encoding = "utf-8")
        assert _BAR_HEIGHT in source, page.name
        assert not re.search(
            r"(?<![\w-])h-\[(?:calc\()?4[48]px", source
        ), f"{page.name} fixes the bar's height"


def test_the_media_pickers_take_chats_scaled_control_height():
    """The picker height moved from a scaled 34px literal to Chat's control-height token; the token
    itself must still scale, or the pill stays put while its text grows."""
    css = (FRONTEND / "index.css").read_text(encoding = "utf-8")
    assert re.search(
        r"--studio-chat-control-height:\s*calc\(\d+px \* var\(--ui-space-scale, 1\)\);", css
    )
    for page in (IMAGES_PAGE, AUDIO_PAGE, VIDEO_PAGE):
        source = page.read_text(encoding = "utf-8")
        assert _MEDIA_PICKER_CLASS in source, page
        # The Load button beside the picker takes the same token.
        assert not re.search(r"!h-\[(?:calc\()?34px", source), page


def test_the_media_rail_fallback_is_the_width_hook_fallback():
    """The CSS fallback must equal the hook's fallback, or the divider jumps on first paint."""
    hook = (FRONTEND / "hooks/use-media-rail-width.ts").read_text(encoding = "utf-8")
    for kind, page in (("images", IMAGES_PAGE), ("audio", AUDIO_PAGE)):
        block = hook.split(f"  {kind}: createPanelWidthStore(", 1)[1].split("}),", 1)[0]
        assert re.search(r"fallback: 408,", block), (kind, block)
        source = page.read_text(encoding = "utf-8")
        assert f'useMediaRailWidth("{kind}")' in source, page
        root = source.split('{...{ [MEDIA_RAIL_ROOT_ATTR]: "" }}', 1)
        assert len(root) == 2, page
        assert "style={railRootStyle}" in root[1].split(">", 1)[0], page
