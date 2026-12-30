# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Model loading and streaming shared by `inference` and `chat`."""

import copy
import json
import os
import re
import sys
import time
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import List, Literal, Optional

import typer

# Mirrors the backend's _CANONICAL_SPEC_MODES; typer validates --speculative-type with it.
SpeculativeType = Literal[
    "auto", "mtp", "dspark", "dflash", "ngram", "mtp+ngram", "off", "ngram-simple"
]

_THINK_OPEN = "<think>"
_THINK_BLOCK = re.compile(rf"{re.escape(_THINK_OPEN)}.*?</think>", re.DOTALL)
_STREAMED_ERROR_PREFIX = "Error: "

# Cloudflare 403s the default urllib User-Agent as a bot.
_USER_AGENT = "unsloth-cli"
_MPI_ENV_PAIRS = (
    ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"),
    ("PMI_RANK", "PMI_SIZE"),
    ("PMIX_RANK", "PMIX_SIZE"),
    ("MPI_RANK", "MPI_WORLD_SIZE"),
    ("MV2_COMM_WORLD_RANK", "MV2_COMM_WORLD_SIZE"),
)

_openers: dict = {}


def _build_opener(follow_redirects: bool, loopback: bool, *handlers):
    import urllib.error
    import urllib.request

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            raise urllib.error.HTTPError(
                req.full_url, code, f"refusing redirect to {newurl}", headers, fp
            )

    handlers = list(handlers)
    # urllib proxies 127.0.0.1 unless no_proxy lists it, leaking the bearer key to http_proxy.
    if loopback:
        handlers.append(urllib.request.ProxyHandler({}))
    if not follow_redirects:
        handlers.append(_NoRedirect)
    return urllib.request.build_opener(*handlers)


def _opener(follow_redirects: bool, loopback: bool):
    key = (follow_redirects, loopback)
    if key not in _openers:
        _openers[key] = _build_opener(follow_redirects, loopback)
    return _openers[key]


def urlopen_no_redirect(
    request,
    timeout,
    *,
    on_connect = None,
):
    """urlopen errors on redirects: following one would send a bearer token to an unvetted base (or
    accept its identity proof), letting a port squatter relay a real Unsloth's response."""
    loopback = is_loopback_url(request.full_url)
    if on_connect is None:
        return _opener(False, loopback).open(request, timeout = timeout)

    import http.client
    import urllib.request

    def track_socket(connection_class):
        class Connection(connection_class):
            def connect(self):
                super().connect()
                on_connect(self.sock)

        return Connection

    class HTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(track_socket(http.client.HTTPConnection), req)

    class HTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req):
            return self.do_open(
                track_socket(http.client.HTTPSConnection), req, context = self._context
            )

    opener = _build_opener(False, loopback, HTTPHandler(), HTTPSHandler())
    return opener.open(request, timeout = timeout)


def urlopen_local(request, timeout):
    """urllib.request.urlopen that never sends a loopback request through a proxy."""
    if not is_loopback_url(request.full_url):
        import urllib.request
        return urllib.request.urlopen(request, timeout = timeout)
    return _opener(True, True).open(request, timeout = timeout)


# load and unload pad the body and commit 200 early, so a late failure rides only in-band under this key; a bare 200 reads as success.
_DEFERRED_ERROR_KEY = "_deferred_error"


def raise_for_deferred_error(url: str, body):
    """Raise the late failure a padded 200 body carries; else return ``body``.

    ``urllib.error.HTTPError`` specifically: it is the class every CLI caller already
    handles for a plain HTTP failure, so existing ``except`` blocks, messages and exit
    codes keep working, and ``.read()`` yields the same ``{"detail": ...}`` shape.
    """
    if not isinstance(body, dict):
        return body
    deferred = body.get(_DEFERRED_ERROR_KEY)
    if not isinstance(deferred, dict):
        return body

    import email.message
    import io
    import urllib.error

    status = deferred.get("status_code")
    if not isinstance(status, int) or isinstance(status, bool):
        status = 500
    detail = full_detail = deferred.get("detail")
    if isinstance(detail, dict) and isinstance(detail.get("message"), str):
        detail = detail["message"]
    if not isinstance(detail, str) or not detail:
        detail = "unknown error" if detail is None else json.dumps(detail)
    headers = email.message.Message()
    headers["Content-Type"] = "application/json"
    raise urllib.error.HTTPError(
        url, status, detail, headers, io.BytesIO(json.dumps({"detail": full_detail}).encode())
    )


def require_completed_padded_body(url: str, body):
    """Return ``body``, or raise if it is not the payload a padded route promised.

    A proxy that gives up mid-pad leaves a 200 with an empty or truncated body, so
    accepting it reports an unfinished load or unload as completed. Only the two padded
    routes commit their status that early, so only they require a payload; ``{}`` is
    rejected too, since that is what a blank body decodes to here. Mirrored by
    ``assertCompletedPaddedBody`` in studio/frontend/src/features/chat/api/padded-response.ts.
    """
    if isinstance(body, dict) and body:
        return body
    raise RuntimeError(
        f"{url} did not report completion: the connection closed before the "
        "server's reply arrived. Check the model's status before retrying."
    )


def read_json_checking_deferred_error(url: str, response):
    """Drain ``response``, then raise any deferred error its body carries.

    Draining matters on its own: stopping at the headers of a padded /load leaves the
    load running, so the caller resumes too early. An incomplete JSON payload is a
    truncated padded reply, not a success (see ``require_completed_padded_body``).
    """
    try:
        raw = response.read()
    finally:
        response.close()
    try:
        body = json.loads(raw.decode(errors = "replace") or "{}")
    except ValueError:
        body = None
    return require_completed_padded_body(url, raise_for_deferred_error(url, body))


_cache_env_seeded = False


def _seed_cache_env() -> None:
    """Without this, unsloth_zoo's relative UNSLOTH_COMPILE_LOCATION resolves against cwd (issue 8865)."""
    global _cache_env_seeded
    if _cache_env_seeded:
        return
    _cache_env_seeded = True
    try:
        from utils.paths.storage_roots import setup_cache_env
        setup_cache_env()
    except Exception:  # noqa: BLE001 - never fail a command over cache placement
        pass


def ensure_studio_backend_path(*, seed_cache_env: bool = True) -> None:
    """Put studio/backend on sys.path, and by default pin the cache locations too.

    `seed_cache_env = False` is for callers that only want to IMPORT a path helper.
    setup_cache_env() creates every cache directory it pins, so seeding it from
    `unsloth start`'s Node discovery turned a read-only lookup into 18 mkdirs under a home
    that may have nothing to do with the command being run -- including one against a remote
    server. Seeding stays on for the ML entry points, where the pins are the point.
    """
    backend_dir = str(Path(__file__).resolve().parents[1] / "studio" / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    if seed_cache_env:
        # After the path insert, before the caller's backend import pulls in unsloth_zoo.compiler.
        _seed_cache_env()


def configure_quiet_logging() -> None:
    import logging

    # The CLI never configures structlog; LOG_LEVEL is exported so the worker inherits it.
    level_name = os.environ.setdefault("LOG_LEVEL", "WARNING").upper()
    level = getattr(logging, level_name, logging.WARNING)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    # Quieting logs must not fail a command before the import that really needs structlog gets to report itself.
    try:
        import structlog
    except ModuleNotFoundError:
        return
    structlog.configure(wrapper_class = structlog.make_filtering_bound_logger(level))
    use_plain_tracebacks()


def use_plain_tracebacks() -> None:
    """Plain tracebacks: structlog's rich default highlights each frame's source (~2 s per llama_cpp.py frame).

    Only the console renderer's exception formatter changes; levels, columns and colors are kept."""
    try:
        import structlog
    except ModuleNotFoundError:
        return
    plain = getattr(structlog.dev, "plain_traceback", None)
    renderer_cls = getattr(structlog.dev, "ConsoleRenderer", None)
    if plain is None or renderer_cls is None:
        return
    processors = list(structlog.get_config().get("processors") or ())
    changed = False
    for index, processor in enumerate(processors):
        if not isinstance(processor, renderer_cls):
            continue
        # A copy, so structlog's builtin default renderer (used again by reset_defaults()) stays as it was.
        renderer = copy.copy(processor)
        if isinstance(getattr(renderer_cls, "exception_formatter", None), property):
            renderer.exception_formatter = plain  # public setter, structlog >= 25.5
        elif hasattr(renderer, "_exception_formatter"):
            renderer._exception_formatter = plain
        else:
            continue
        processors[index] = renderer
        changed = True
    if changed:
        structlog.configure(processors = processors)


def _parse_nonnegative_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _first_mpi_env_pair() -> tuple[Optional[int], Optional[int]]:
    for rank_name, size_name in _MPI_ENV_PAIRS:
        rank = _parse_nonnegative_int(os.environ.get(rank_name))
        world_size = _parse_nonnegative_int(os.environ.get(size_name))
        if rank is not None and world_size is not None and world_size > 1 and rank < world_size:
            return rank, world_size
    return None, None


def _json_rank_count_from_env(name: str) -> Optional[int]:
    value = os.environ.get(name)
    if not value:
        return None
    try:
        if value.lstrip().startswith(("[", "{")):
            data = json.loads(value)
        else:
            with open(value, "r", encoding = "utf-8") as f:
                data = json.load(f)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return None
    if isinstance(data, list):
        return len(data)
    if isinstance(data, dict) and isinstance(data.get("hosts"), list):
        return len(data["hosts"])
    return None


def mlx_distributed_info() -> tuple[bool, int, Optional[int]]:
    """Return launch-context metadata without initializing MLX distributed."""
    rank = _parse_nonnegative_int(os.environ.get("MLX_RANK"))
    world_size = _parse_nonnegative_int(os.environ.get("MLX_WORLD_SIZE"))
    if rank is not None:
        if (
            world_size is not None
            and world_size > 1
            and rank < world_size
            and os.environ.get("NCCL_HOST_IP")
            and os.environ.get("NCCL_PORT")
        ):
            return True, rank, world_size
        inferred_size = _json_rank_count_from_env("MLX_HOSTFILE")
        if inferred_size is not None and inferred_size > 1 and rank < inferred_size:
            return True, rank, inferred_size
        inferred_size = _json_rank_count_from_env("MLX_IBV_DEVICES")
        if (
            inferred_size is not None
            and inferred_size > 1
            and rank < inferred_size
            and os.environ.get("MLX_JACCL_COORDINATOR")
        ):
            return True, rank, inferred_size
        return False, 0, None

    mpi_rank, mpi_world_size = _first_mpi_env_pair()
    return mpi_rank is not None, mpi_rank or 0, mpi_world_size


def mlx_distributed_uses_mpi() -> bool:
    """Whether the current distributed context was launched through MPI."""
    return (
        _parse_nonnegative_int(os.environ.get("MLX_RANK")) is None
        and _first_mpi_env_pair()[0] is not None
    )


@contextmanager
def quiet_if_nonzero_mlx_rank():
    """Silence parent and child-process stdout/stderr on nonzero ranks."""
    if mlx_distributed_info()[1] == 0:
        yield
        return

    sys.stdout.flush()
    sys.stderr.flush()
    saved_stdout_fd = os.dup(1)
    saved_stderr_fd = os.dup(2)
    with open(os.devnull, "w", encoding = "utf-8") as devnull:
        try:
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            with redirect_stdout(devnull), redirect_stderr(devnull):
                yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved_stdout_fd, 1)
            os.dup2(saved_stderr_fd, 2)
            os.close(saved_stdout_fd)
            os.close(saved_stderr_fd)


class _Reply(str):
    # Carries the answer apart from reasoning, so literal tags in it are not taken for reasoning.
    def __new__(
        cls,
        text: str,
        answer: Optional[str] = None,
    ):
        reply = super().__new__(cls, text)
        reply.answer = text if answer is None else answer
        return reply


def _answer_outside_thoughts(text: str, provenance: dict) -> str:
    spans = [{"at": 0, **wrap} for wrap in provenance.get("wraps", ())]
    spans += provenance.get("later", ())
    answer, pos = "", 0
    for span in spans:
        answer += text[pos : span["at"]]
        end = span["at"] + len(_THINK_OPEN) + span["len"]
        if not text.startswith("</think>", end):
            return answer
        pos = end + len("</think>")
    return answer + text[pos:]


def visible_text(
    text: str,
    show_thinking: bool,
    final: bool = False,
) -> str:
    if show_thinking:
        return text
    if isinstance(text, _Reply):
        return _Reply(text.answer)
    text = _THINK_BLOCK.sub("", text)
    # Hold back an unclosed trailing <think> so reasoning never leaks mid-stream.
    open_idx = text.find(_THINK_OPEN)
    if open_idx != -1:
        text = text[:open_idx]
    if final:
        # Ended stream: a trailing "<" or "<th" can no longer become <think>.
        return text
    max_prefix = min(len(text), len(_THINK_OPEN) - 1)
    for size in range(max_prefix, 0, -1):
        if _THINK_OPEN.startswith(text[-size:]):
            return text[:-size]
    return text


def stream_to_stdout(stream, show_thinking: bool) -> str:
    # Backends yield the full text-so-far each step (llama.cpp ends with a metadata dict, skipped).
    raw = ""
    shown = ""
    for chunk in stream:
        if not isinstance(chunk, str):
            continue
        raw = chunk
        rendered = visible_text(chunk, show_thinking)
        delta = rendered[len(shown) :]
        if delta:
            sys.stdout.write(delta)
            sys.stdout.flush()
            shown = rendered
    tail = visible_text(raw, show_thinking, final = True)[len(shown) :]
    if tail:
        sys.stdout.write(tail)
    sys.stdout.write("\n")
    sys.stdout.flush()
    return raw


# A "[label]" that a later "[label]: url" line would turn into a link.
_LINK_LABEL = re.compile(r"\[(?!\s*\])(?:\\.|[^\[\]\\])+\]", re.DOTALL)
_LINE_BREAK = re.compile(r"\r\n?|\n")


class _LatestMarkdown:
    # visible_text() and Markdown() each scan the whole reply: run them per drawn frame, not per chunk.
    def __init__(self, show_thinking: bool):
        self.state = ("", False)  # (raw, final), swapped whole so the Live thread never sees a mix
        self._show_thinking = show_thinking
        self._key = None
        self._rows = None
        self._redraw_at = 0.0
        self._forget_printed()

    def _forget_printed(self):
        # text[:_mark] is final on screen; _start opens its last block.
        self._printed = ""
        self._start = self._mark = 0
        self._in_fence = False
        self._refs = {}
        self._skip = (None, 0)

    def _text(self, state):
        return visible_text(state[0], self._show_thinking, final = state[1])

    def __rich_console__(self, console, options):
        from rich.segment import Segment
        from rich.text import Text

        if self._rows is None:  # Files, pipes and notebooks: the finished reply, once.
            text = self._text(self.state)
            yield _literal_html_markdown(text) if text.strip() else Text("")
            return
        for row in self._rows:
            yield from row
            yield Segment.line()

    def _render(
        self,
        console,
        text,
        in_fence = False,
    ):
        if not text.strip():
            return []
        rows = console.render_lines(
            _literal_html_markdown(text, {"references": dict(self._refs)}),
            console.options,
            pad = False,
        )
        rows = [_unpadded(row) for row in rows]
        # An open code block has a blank row below it that moves down as code arrives.
        return rows[:-1] if in_fence else rows

    def advance(self, console, *, final):
        """Set the rows to redraw; return the finished rows above them, to print once."""
        state, (width, height) = self.state, console.size
        key = (state, width, height, final)
        if key == self._key:
            return []
        started = time.monotonic()
        # A block that cannot be split may get slow to draw: leave most of the time to the reply.
        if started < self._redraw_at and not final:
            return []
        text = self._text(state)
        if not text.startswith(self._printed):
            self._forget_printed()
        rows = self._render(console, text[self._start :])
        if self._start < self._mark:
            if self._skip[0] != width:
                printed = self._render(console, text[self._start : self._mark], self._in_fence)
                self._skip = (width, len(printed))
            skip = self._skip[1]
        else:  # Rich begins a list with a blank row.
            skip = int(self._mark > 0 and _plain(rows[:1]) == [""])
        done = []
        if not final:
            cut = self._cut(text, height, len(rows) - skip > height)
            if cut:
                start, mark, in_fence, refs = cut
                previous_refs, self._refs = self._refs, refs
                above = self._render(console, text[self._start : mark], in_fence)
                if skip < len(above) and _plain(above) == _plain(rows[: len(above)]):
                    done = rows[skip : len(above)]
                    self._start, self._mark, self._in_fence = start, mark, in_fence
                    self._printed = text[:mark]
                    self._skip = (None, 0)
                    skip = len(above)
                else:
                    self._refs = previous_refs
        rows = rows[skip:]
        # The cursor cannot go above the window: a taller area leaves a copy behind on every redraw.
        self._rows = (rows if final else rows[-height:]) if text.strip() else [[]]
        self._key = key
        finished = time.monotonic()
        self._redraw_at = finished + 3 * (finished - started)
        return done

    def _cut(self, text, height, too_tall):
        """Where the reply can be split: (last block's start, end, inside a code block, link targets)."""
        # Only whole lines: "2" ends the list above it and "2." continues it.
        tail = text[self._start : max(text.rfind("\n") + 1, self._start)]
        env = {"references": dict(self._refs)}
        tokens = _literal_html_markdown(tail, env).parsed
        if not isinstance(tokens, list):
            return None
        starts, items, limit = [], [], None
        for index, token in enumerate(tokens):
            # The "[x] " of a task list is no label.
            box = (
                token.content[:4] in ("[x] ", "[X] ") and tokens[index - 2].type == "list_item_open"
            )
            if token.level == 0 and token.map and token.nesting >= 0:
                starts.append(token.map[0])
                items, last = [], token
            elif token.level == 1 and token.type == "list_item_open":
                items.append(token.map[0])
            elif (
                token.type == "inline"
                and _LINK_LABEL.search(token.content, 4 if box else 0)
                and any(child.type == "text" and "[" in child.content for child in token.children)
            ):
                limit = token.map[0] if token.map else starts[-1]
                break
        if not starts:
            return None
        ends = [0, *(match.end() for match in _LINE_BREAK.finditer(tail))]
        if limit is not None:
            starts, items = ([line for line in lines if line <= limit] for lines in (starts, items))
        start, line, in_fence = starts[-2] if len(starts) > 1 else 0, starts[-1], False
        if too_tall and limit is None and last.type == "fence":
            line_in_code = last.map[1] - height // 2
            if line_in_code > last.map[0] + 1:
                start, line, in_fence = last.map[0], line_in_code, True
        elif too_tall and len(items) > 1:
            first = int(last.attrs.get("start", 1))
            number = first + len(items) - 1
            item = tail[ends[items[-1]] :].lstrip(" ")
            # The tenth item widens the number column of the ones above it.
            if last.type == "bullet_list_open" or (
                number >= 9 and item.startswith((f"{number}.", f"{number})"))
            ):
                start = line = items[-1]
            # Rich counts up from the first number, whatever the items say ("1." for each).
            elif first < 10 <= number + 1:
                start, line = last.map[0], items[-1]
        mark = self._start + ends[line]
        if mark <= self._mark:
            return None
        return self._start + ends[start], mark, in_fence, env["references"]


def _unpadded(row):
    # Spaces up to the edge wrap into a second row when the window gets narrower or "^C" is echoed.
    while row and not (row[-1].style and row[-1].style.bgcolor):
        text = row[-1].text.rstrip(" ")
        if text:
            return [*row[:-1], row[-1]._replace(text = text)]
        row = row[:-1]
    return row


def _plain(rows):
    return ["".join(segment.text for segment in row).rstrip() for row in rows]


def _literal_html_markdown(text, env = None):
    from rich.markdown import Markdown

    markdown = Markdown("")
    # Rich < 13.2 uses CommonMark, which produces a tree instead of tokens.
    if not isinstance(markdown.parsed, list):
        return Markdown(text)

    from markdown_it import MarkdownIt

    parser = MarkdownIt().enable("strikethrough").disable("html_block")
    # Rich added Markdown tables in 13.4.
    if "table_open" in markdown.elements:
        parser.enable("table")
    tokens = parser.parse(text, env)
    for token in tokens:
        for child in token.children or ():
            if child.type == "html_inline":
                child.type = "text"
    markdown.markup = text
    markdown.parsed = tokens
    return markdown


def stream_markdown(stream, show_thinking: bool, *, console) -> str:
    from rich.live import Live
    from rich.segment import Segment, Segments

    class _ReplyLive(Live):
        def refresh(self):
            with self._lock:
                done = ()
                if console.is_interactive and not console.is_jupyter:
                    done = view.advance(console, final = not self.is_started)
                if done:
                    line = Segment.line()
                    console.print(Segments([part for row in done for part in (*row, line)]))
                else:
                    super().refresh()

    raw = ""
    view = _LatestMarkdown(show_thinking)
    with _ReplyLive(view, console = console, refresh_per_second = 12, vertical_overflow = "visible"):
        for chunk in stream:
            if isinstance(chunk, str):
                raw = chunk
                view.state = (raw, False)
        view.state = (raw, True)
    return raw


def collect_stream(stream, show_thinking: bool) -> str:
    raw = ""
    for chunk in stream:
        if isinstance(chunk, str):
            raw = chunk
    return visible_text(raw, show_thinking, final = True)


def raise_on_streamed_error(stream):
    # Match backend errors by GenStreamError type, not the Error: text prefix, so completion text opening with Error: is not misread.
    try:
        ensure_studio_backend_path()
        from core.inference.orchestrator import GenStreamError
    except Exception:
        GenStreamError = None
    for chunk in stream:
        if GenStreamError is not None and isinstance(chunk, GenStreamError):
            raise RuntimeError(str(chunk)[len(_STREAMED_ERROR_PREFIX) :].strip() or "Unknown error")
        yield chunk


def render_columns(
    left_label: str,
    left_text: str,
    right_label: str,
    right_text: str,
    *,
    console = None,
) -> None:
    from rich import box
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    table = Table(box = box.MINIMAL, expand = True, padding = (0, 1), pad_edge = False)
    table.add_column(left_label, header_style = "bold yellow", ratio = 1, overflow = "fold")
    table.add_column(right_label, header_style = "bold magenta", ratio = 1, overflow = "fold")
    table.add_row(Text(left_text or ""), Text(right_text or ""))
    (console or Console()).print(table)


def stats_hit_token_limit(stats) -> bool:
    """Token limit hit: safetensors sets truncated; MLX/llama-server set finish_reason=length."""
    if not isinstance(stats, dict):
        return False
    return bool(stats.get("truncated")) or stats.get("finish_reason") == "length"


_IMAGE_MIME_TYPES = {
    "BMP": "image/bmp",
    "GIF": "image/gif",
    "JPEG": "image/jpeg",
    "MPO": "image/jpeg",
    "PNG": "image/png",
    "TIFF": "image/tiff",
    "WEBP": "image/webp",
}


def image_part(path) -> dict:
    """An OpenAI image_url part carrying the file as a data URL, the shape Studio's chat sends."""
    import base64
    import io

    file = Path(path).expanduser()
    try:
        data = file.read_bytes()
    except OSError as exc:
        raise ValueError(f"can't read image {file}: {exc.strerror or exc}") from None
    # Without Pillow nothing could tell a real picture from a renamed text file.
    try:
        from PIL import Image
    except ImportError:
        raise ValueError("reading images needs Pillow: pip install pillow") from None
    try:
        with Image.open(io.BytesIO(data)) as picture:
            image_format = picture.format
            picture.verify()
    except Exception:
        raise ValueError(f"{file} is not an image file Unsloth can read") from None
    mime = _IMAGE_MIME_TYPES.get(image_format) or Image.MIME.get(image_format, "image/png")
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def user_turn(text: str, images: Optional[list] = None) -> dict:
    """A user message; attached images go ahead of the text, as Studio orders them."""
    if not images:
        return {"role": "user", "content": text}
    return {"role": "user", "content": [*images, {"type": "text", "text": text}]}


def _image_payload(part) -> Optional[str]:
    if not isinstance(part, dict) or part.get("type") != "image_url":
        return None
    url = (part.get("image_url") or {}).get("url") or ""
    if not url.startswith("data:"):
        return None
    return url.partition(",")[2] or None


def _local_image_request(messages: list, several: bool):
    """Image markers and payloads in order; one-image models see only the newest turn's image."""
    owners = []  # (message index, user ordinal, payloads)
    ordinal = 0
    for index, message in enumerate(messages):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, list):
            payloads = [p for p in map(_image_payload, content) if p]
            if payloads:
                owners.append((index, ordinal, payloads))
        ordinal += 1
    if not owners:
        return messages, None, None
    if not several:
        if len(owners[-1][2]) > 1:
            raise ValueError("this model reads one image per message; attach one image at a time")
        owners = owners[-1:]
    kept = {index: len(payloads) for index, _, payloads in owners}
    rebuilt = []
    for index, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, list):
            rebuilt.append(message)
            continue
        text = "\n".join(
            part.get("text") or ""
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
        if index in kept:
            markers = [{"type": "image"} for _ in range(kept[index])]
            rebuilt.append({**message, "content": [*markers, {"type": "text", "text": text}]})
        else:
            rebuilt.append({**message, "content": text})
    images = [payload for _, _, payloads in owners for payload in payloads]
    return rebuilt, images, owners[-1][1]


class ChatBackend:
    """Uniform stream()/close() over the llama-server and Unsloth backends."""

    def __init__(self, kind: str, backend) -> None:
        self._kind = kind  # "gguf" | "unsloth"
        self._backend = backend
        self.reply_hit_token_limit = False

    def _model_entry(self) -> dict:
        backend = self._backend
        return (getattr(backend, "models", None) or {}).get(
            getattr(backend, "active_model_name", None)
        ) or {}

    @property
    def supports_images(self) -> bool:
        if self._kind == "gguf":
            return bool(getattr(self._backend, "is_vision", False))
        return bool(self._model_entry().get("is_vision"))

    def stream(
        self,
        messages: list,
        *,
        system_prompt: str,
        temperature: Optional[float],
        top_p: Optional[float],
        top_k: Optional[int],
        max_new_tokens: Optional[int],
        repetition_penalty: Optional[float],
        enable_thinking: bool,
        use_adapter: Optional[bool] = None,
    ):
        self.reply_hit_token_limit = False
        ensure_studio_backend_path(seed_cache_env = False)
        from utils.inference.inference_config import resolve_effective_sampling

        model_id = getattr(
            self._backend, "model_identifier" if self._kind == "gguf" else "active_model_name", None
        )
        if self._kind == "gguf":
            from core.inference.llama_cpp import _extra_args_set_any_flag

            # These pass-throughs render a template the flags were not read from.
            supports_reasoning = getattr(
                self._backend, "supports_reasoning", False
            ) and not _extra_args_set_any_flag(
                getattr(self._backend, "extra_args", None),
                {"--chat-template", "--chat-template-file", "--no-jinja"},
            )
            style = getattr(self._backend, "reasoning_style", None)
            always_on = getattr(self._backend, "reasoning_always_on", False)
        else:
            from core.inference.chat_template_helpers import _selected_template_strings_from_value
            from core.inference.llama_cpp import detect_reasoning_flags

            info = (getattr(self._backend, "models", {}).get(model_id) or {}).get(
                "chat_template_info"
            ) or {}
            selected = _selected_template_strings_from_value(info.get("template"))
            flags = detect_reasoning_flags(
                selected[0] if selected else None, model_id, log_level = "debug"
            )
            supports_reasoning = flags["supports_reasoning"]
            style = flags["reasoning_style"]
            always_on = flags["reasoning_always_on"]
        # An effort-only template has no off switch: thinking off still renders a low effort.
        always_on = always_on or style == "reasoning_effort"
        thinking = (always_on or enable_thinking) if supports_reasoning else None
        # Instruct-2507 never reasons (its template still parses <think>); -GGUF ids miss its defaults.
        if re.search(r"qwen3[-_].*instruct[-_]2507", (model_id or "").lower()):
            thinking = False
        sampling = resolve_effective_sampling(
            model_id,
            dict(
                temperature = temperature,
                top_p = top_p,
                top_k = top_k,
                repetition_penalty = repetition_penalty,
            ),
            thinking = thinking,
        )
        if self._kind == "gguf":
            # llama-server takes the system prompt as the first message.
            msgs = list(messages)
            if system_prompt:
                msgs = [{"role": "system", "content": system_prompt}, *msgs]
            provenance: dict = {}
            # A template override hides the reasoning flags, not the model's inline <think>.
            parse_inline = bool(thinking) or (
                thinking is None and getattr(self._backend, "supports_reasoning", False)
            )
            return self._watch_metadata(
                self._backend.generate_chat_completion(
                    messages = msgs,
                    max_tokens = max_new_tokens,
                    enable_thinking = enable_thinking,
                    reasoning_provenance = provenance,
                    **sampling,
                ),
                provenance,
                parse_inline = parse_inline,
            )
        holder: dict = {}
        several = bool(
            (self._model_entry().get("chat_template_info") or {}).get("accepts_multiple_images")
        )
        messages, images, image_ordinal = _local_image_request(messages, several)
        gen_kwargs = dict(
            messages = messages,
            system_prompt = system_prompt,
            max_new_tokens = max_new_tokens,
            enable_thinking = enable_thinking,
            stats_holder = holder,
            **sampling,
        )
        if images:
            gen_kwargs.update(images = images, image_ordinal = image_ordinal)
        if use_adapter is not None:
            stream = self._backend.generate_with_adapter_control(
                use_adapter = use_adapter, **gen_kwargs
            )
        else:
            stream = self._backend.generate_chat_response(**gen_kwargs)
        return self._watch_stats(stream, holder)

    def _watch_metadata(self, stream, provenance: dict, parse_inline: bool):
        """llama-server closes a turn with a metadata event carrying the finish reason."""
        for chunk in stream:
            if isinstance(chunk, dict) and chunk.get("type") == "metadata":
                self.reply_hit_token_limit = chunk.get("finish_reason") == "length"
            # A thinking turn the server split nothing out of may still carry inline <think> reasoning.
            if isinstance(chunk, str) and (provenance or not parse_inline):
                chunk = _Reply(chunk, _answer_outside_thoughts(chunk, provenance))
            yield chunk

    def _watch_stats(self, stream, holder: dict):
        """The worker fills the holder once the turn is done, so read it at the end."""
        yield from stream
        self.reply_hit_token_limit = stats_hit_token_limit(holder.get("stats"))

    def close(self) -> None:
        # Kill the worker directly: unload_model waits for an ack compare mode can swallow.
        try:
            if self._kind == "gguf":
                self._backend.unload_model()
            else:
                self._backend._shutdown_subprocess(timeout = 2.0)
        except Exception:
            pass

    def share_distributed_object(
        self,
        obj,
        *,
        timeout = 300.0,
    ):
        if self._kind != "unsloth" or not hasattr(self._backend, "share_distributed_object"):
            raise RuntimeError(
                "Distributed MLX chat requires the Unsloth MLX backend; "
                f"backend '{self._kind}' cannot broadcast chat turns."
            )
        return self._backend.share_distributed_object(obj, timeout = timeout)


def resolve_model_config(
    model: str,
    *,
    hf_token: Optional[str],
    defer_hub_errors: bool = False,
):
    ensure_studio_backend_path()
    from core.inference import hub_replay
    from utils.models import ModelConfig
    from utils.models.model_config import LocalModelMissingError

    from unsloth_cli.commands.studio import _split_repo_variant

    repo, variant = (
        (model, None)
        if os.path.exists(model) or model.startswith(("ollama/", "ollama-manifest:"))
        else _split_repo_variant(model)
    )
    asked = SimpleNamespace(hf_repo = repo, hf_variant = variant, hf_token = hf_token)
    try:
        with hub_replay.chat_load(asked) as session:
            model_config = ModelConfig.from_identifier(
                model_id = repo, hf_token = hf_token, gguf_variant = variant
            )
            if session is not None:
                session.complete = getattr(model_config, "is_gguf", False)
    except LocalModelMissingError as exc:
        # The server may run where this path exists (WSL, a container), so let it answer first.
        if defer_hub_errors:
            return SimpleNamespace(
                display_name = Path(repo).name or repo,
                is_gguf = repo.lower().endswith(".gguf"),
                is_lora = False,
                path = repo,
                base_model = None,
                gguf_variant = variant,
                unresolved = True,
            )
        typer.echo(f"Error: {exc}", err = True)
        raise typer.Exit(code = 1)
    except ValueError as exc:
        if not variant:
            raise
        # A warm Unsloth server may hold this quant (and the token); fail only on a local load.
        if defer_hub_errors:
            return SimpleNamespace(
                display_name = f"{repo.rsplit('/', 1)[-1]} ({variant})",
                is_gguf = True,
                is_lora = False,
                path = None,
                base_model = None,
                gguf_variant = variant,
                unresolved = True,
            )
        typer.echo(f"Error: {exc}", err = True)
        raise typer.Exit(code = 1)
    if not model_config:
        typer.echo("Could not resolve model config", err = True)
        raise typer.Exit(code = 1)
    return model_config


def _validate_llama_extra_args_or_exit(llama_extra_args: Optional[List[str]]) -> list[str]:
    from core.inference.llama_server_args import validate_extra_args
    try:
        return validate_extra_args(llama_extra_args)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err = True)
        raise typer.Exit(code = 1)


def _load_gguf_backend(
    model_config,
    *,
    hf_token,
    max_seq_length,
    tensor_parallel: bool = False,
    speculative_type: Optional[SpeculativeType] = None,
    spec_draft_n_max: Optional[int] = None,
    llama_extra_args: Optional[List[str]] = None,
):
    ensure_studio_backend_path()
    from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend
    from core.inference.tensor_fallback import load_with_tensor_fallback

    llama_backend = LlamaCppBackend()
    extra_args = _validate_llama_extra_args_or_exit(llama_extra_args)
    intent_fields = dict(
        hf_variant = model_config.gguf_variant,
        model_identifier = model_config.identifier,
        is_vision = model_config.is_vision,
        n_ctx = max_seq_length,
    )
    if model_config.gguf_hf_repo:
        intent_fields.update(hf_repo = model_config.gguf_hf_repo, hf_token = hf_token)
    else:
        intent_fields.update(
            gguf_path = model_config.gguf_file,
            mmproj_path = model_config.gguf_mmproj_file,
            mtp_draft_path = model_config.gguf_mtp_file,
            dspark_draft_path = model_config.gguf_dspark_file,
            dflash_draft_path = model_config.gguf_dflash_file,
        )
    if speculative_type is not None:
        intent_fields["speculative_type"] = speculative_type
    if spec_draft_n_max is not None:
        intent_fields["spec_draft_n_max"] = spec_draft_n_max

    async def _attempt_gguf_load(
        requested_tensor_parallel: bool, attempt_extra_args: Optional[List[str]]
    ) -> bool:
        return llama_backend.load_model(
            GgufLoadIntent(
                **intent_fields,
                tensor_parallel = requested_tensor_parallel,
                extra_args = attempt_extra_args,
            )
        )

    import asyncio

    from utils.security.gguf_scan import GgufReviewRequired, approve

    def _load() -> bool:
        return asyncio.run(
            load_with_tensor_fallback(
                _attempt_gguf_load,
                requested_tensor = tensor_parallel,
                extra_args = extra_args,
                label = model_config.identifier,
            )
        )

    try:
        loaded = _load()
    except GgufReviewRequired as exc:
        _review_gguf_or_exit(exc.review.payload())
        approve(exc.review.fingerprint)
        loaded = _load()
    if not loaded:
        typer.echo("Model load failed", err = True)
        raise typer.Exit(code = 1)
    return ChatBackend("gguf", llama_backend)


_SECURITY_BLOCKS = ("malware_blocked", "remote_code_blocked")


def _http_error_detail(exc: Exception):
    """The server's cause, a text or a dict. The body can be read only once."""
    import urllib.error

    if not isinstance(exc, urllib.error.HTTPError):
        return None
    try:
        body = json.loads(exc.read() or b"{}")
        return body.get("detail") or body.get("error", {}).get("message")
    except Exception:
        return None


def _gguf_review_of(detail) -> Optional[dict]:
    kinds = ("gguf_review_required", "gguf_blocked")
    return detail if isinstance(detail, dict) and detail.get("error_kind") in kinds else None


def _review_gguf_or_exit(review: dict) -> None:
    """Shows what the GGUF check flagged; returns only when the user chose to load it anyway."""
    typer.echo(f"Warning: the model file {review.get('model_name')} was flagged:", err = True)
    for finding in review.get("findings") or ():
        typer.echo(
            f"  [{finding.get('severity')}] {finding.get('check')}: {finding.get('evidence')!r}"
            f" ({finding.get('file')})",
            err = True,
        )
    if not review.get("approvable"):
        typer.echo(
            "Error: it can make the model give you commands that start harmful programs, so it was "
            "not loaded. To use it, pass your own chat template: "
            "--llama-extra-arg=--chat-template-file --llama-extra-arg FILE",
            err = True,
        )
    elif not sys.stdin.isatty():
        typer.echo("Error: run this in a terminal, or load it in Unsloth, to review it.", err = True)
    elif typer.confirm("Load it anyway? Only do this if you trust its author.", err = True):
        return
    raise typer.Exit(code = 1)


def _http_error_text(exc: Exception, detail = None) -> str:
    # str(HTTPError) is only "HTTP Error <code>: <reason>"; the server's cause is in the body.
    import urllib.error
    if isinstance(exc, urllib.error.HTTPError):
        detail = detail or _http_error_detail(exc)
        if isinstance(detail, dict):
            detail = detail.get("message")
        if isinstance(detail, str) and detail:
            return f"HTTP Error {exc.code}: {detail}"
    return str(exc)


def _exit_if_refused_load(
    model: str,
    reason: str,
    trust_remote_code: bool,
    error_kind: Optional[str] = None,
) -> None:
    if error_kind in _SECURITY_BLOCKS:
        typer.echo(f"Error: {reason}", err = True)
        typer.echo(
            "The repository security scan refused this load; --trust-remote-code never "
            "overrides it.",
            err = True,
        )
        raise typer.Exit(code = 1)
    # transformers and the server both phrase this refusal with the kwarg name.
    if trust_remote_code or "trust_remote_code" not in reason:
        return
    typer.echo(
        f"Error: {model} needs its own modelling code to load. If you trust this repository, "
        "rerun with --trust-remote-code (it executes Python from the repo).",
        err = True,
    )
    raise typer.Exit(code = 1)


def load_chat_backend(
    model: str,
    *,
    hf_token: Optional[str],
    max_seq_length: int,
    load_in_4bit: bool,
    tensor_parallel: bool = False,
    speculative_type: Optional[SpeculativeType] = None,
    spec_draft_n_max: Optional[int] = None,
    llama_extra_args: Optional[List[str]] = None,
    trust_remote_code: bool = False,
    model_config = None,
    fresh_backend: bool = False,
):
    """Load model in-process, GGUF via llama-server else the orchestrator; fresh_backend uses a
    private orchestrator so a second model (compare's base column) runs alongside."""
    from unsloth_cli._studio_deps import studio_backend_imports

    with studio_backend_imports("unsloth inference", studio_only = True), quiet_if_nonzero_mlx_rank():
        is_mlx_distributed, rank, _world_size = mlx_distributed_info()
        if model_config is None:
            model_config = resolve_model_config(model, hf_token = hf_token)

        if is_mlx_distributed and model_config.is_gguf:
            if rank == 0:
                typer.echo(
                    "Distributed MLX inference does not support GGUF/llama.cpp models. "
                    "Use a non-GGUF MLX model under mlx.launch, or run GGUF without "
                    "mlx.launch.",
                    err = True,
                )
            raise typer.Exit(code = 1)

        if rank == 0:
            typer.echo(f"Loading {model}", err = True)

        if model_config.is_gguf:
            return _load_gguf_backend(
                model_config,
                hf_token = hf_token,
                max_seq_length = max_seq_length,
                tensor_parallel = tensor_parallel,
                speculative_type = speculative_type,
                spec_draft_n_max = spec_draft_n_max,
                llama_extra_args = llama_extra_args,
            )

        if fresh_backend:
            ensure_studio_backend_path()
            from core.inference import InferenceOrchestrator
            backend = InferenceOrchestrator()
        else:
            ensure_studio_backend_path()
            from core.inference import get_inference_backend
            backend = get_inference_backend()
        try:
            load_kwargs = dict(
                config = model_config,
                max_seq_length = max_seq_length,
                load_in_4bit = load_in_4bit,
                hf_token = hf_token,
                tensor_parallel = tensor_parallel,
                mlx_distributed = is_mlx_distributed,
            )
            if trust_remote_code:
                load_kwargs["trust_remote_code"] = trust_remote_code
            loaded = backend.load_model(**load_kwargs)
        except Exception as exc:
            _exit_if_refused_load(
                model, str(exc), trust_remote_code, getattr(exc, "error_kind", None)
            )
            if not is_mlx_distributed:
                raise
            if rank == 0:
                typer.echo(str(exc) or "Model load failed", err = True)
            raise typer.Exit(code = 1)
        if not loaded:
            typer.echo("Model load failed", err = True)
            raise typer.Exit(code = 1)
    return ChatBackend("unsloth", backend)


def _loopback_candidate_bases(base: str) -> list:
    """IP bases to try for localhost, 127.0.0.1 first (``unsloth studio``'s default bind); other hosts unchanged."""
    from urllib.parse import urlparse

    parsed = urlparse(base)
    if (parsed.hostname or "").lower() != "localhost":
        return [base]
    import socket

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        ips = {
            ai[4][0] for ai in socket.getaddrinfo(parsed.hostname, port, type = socket.SOCK_STREAM)
        }
    except Exception:
        return [base]
    ordered = sorted(ips, key = lambda ip: (ip != "127.0.0.1", ip))
    bases = [
        f"{parsed.scheme}://" + (f"[{ip}]:{port}" if ":" in ip else f"{ip}:{port}")
        for ip in ordered
    ]
    return bases or [base]


_STUDIO_SERVICE_MARKER = "Unsloth UI Backend"


def _recorded_loopback_bases(address: Optional[str], port: str) -> list:
    """Loopback bases for a recorded address; the wrong family hits whoever holds that port."""
    import ipaddress

    loopback, parsed_any = set(), False
    for text in (address or "").split(","):
        try:
            ip = ipaddress.ip_address(text.strip())
        except ValueError:
            continue
        parsed_any = True
        if ip.is_unspecified:
            loopback.add(ipaddress.ip_address("::1" if ip.version == 6 else "127.0.0.1"))
        elif ip.is_loopback:
            loopback.add(ip)
    if not parsed_any:
        loopback.add(ipaddress.ip_address("127.0.0.1"))
    return [
        f"http://[{ip.compressed}]:{port}" if ip.version == 6 else f"http://{ip.compressed}:{port}"
        for ip in sorted(loopback, key = lambda ip: (ip.version, ip.compressed))
    ]


def _recorded_studio_bases(tried: list):
    from unsloth_cli.commands.studio import (
        PID_FILE_GLOB,
        STUDIO_HOME,
        _pid_alive,
        _pid_is_studio_server,
        _read_pid_record,
    )

    seen = set(tried)
    try:
        paths = sorted(STUDIO_HOME.glob(PID_FILE_GLOB))
    except OSError:
        return
    for path in paths:
        match = re.fullmatch(r"studio-(\d+)-\d+\.pid", path.name)
        record = _read_pid_record(path) if match else None
        if record is None:
            continue
        pid, created, address = record
        if not _pid_alive(pid) or not _pid_is_studio_server(pid, [created]):
            continue
        for candidate in _recorded_loopback_bases(address, match.group(1)):
            if candidate not in seen:
                seen.add(candidate)
                yield candidate


def _answers_as_studio(base: str, timeout: float) -> bool:
    import urllib.request
    request = urllib.request.Request(f"{base}/api/health", headers = {"User-Agent": _USER_AGENT})
    try:
        with urlopen_local(request, timeout = timeout) as response:
            # A live port is not Studio: a stranger answering every path would get our key.
            body = json.loads(response.read(65536).decode() or "{}")
            return body.get("service") == _STUDIO_SERVICE_MARKER
    except Exception:
        return False


def find_studio_server(timeout: float = 3.0) -> Optional[str]:
    base = os.environ.get("UNSLOTH_STUDIO_URL", "http://127.0.0.1:8888").rstrip("/")
    candidates = _loopback_candidate_bases(base)
    # Use the first loopback address that answers, so the flow talks to that exact address.
    found = next((c for c in candidates if _answers_as_studio(c, timeout)), None)
    if os.environ.get("UNSLOTH_STUDIO_URL"):
        return found
    recorded = list(_recorded_studio_bases(candidates))
    # Another install may own the default port: prefer the server this install recorded.
    if found is not None and (not recorded or verify_studio_identity(found, timeout)):
        return found
    return next((c for c in recorded if _answers_as_studio(c, timeout)), found)


def is_loopback_url(base: str) -> bool:
    """True only when *base* resolves to loopback. find_studio_server() trusts a
    base after only a health probe, so credentials are auto-sent only to loopback
    (a local Unsloth or an SSH tunnel on 127.0.0.1), the targets the auto flows mean."""
    from urllib.parse import urlparse

    host = (urlparse(base).hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        import ipaddress
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def verify_studio_identity(base: str, timeout: float = 3.0) -> bool:
    """Confirm `base` is really this machine's Unsloth before sending a secret.

    Send a random nonce to /api/auth/identity and check the returned HMAC against
    the one computed from the local same-user secret; an endpoint without that
    secret (port squatter, remote/fake) can't match. Fails closed on any error."""
    import base64
    import hmac as _hmac
    import json
    import secrets as _secrets
    import socket
    import urllib.request
    from urllib.parse import urlparse

    try:
        import studio.backend.core  # noqa: F401  puts studio/backend on sys.path
        from studio.backend.auth import storage
    except Exception:
        return False

    parsed = urlparse(base)
    host = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    # Resolve once and talk to that concrete address, binding the proof to (address, port): localhost may hit a squatter on ::1.
    try:
        ip = socket.getaddrinfo(host, port, type = socket.SOCK_STREAM)[0][4][0]
    except Exception:
        return False
    netloc = f"[{ip}]:{port}" if ":" in ip else f"{ip}:{port}"
    nonce = _secrets.token_bytes(32)
    query = base64.urlsafe_b64encode(nonce).decode()
    request = urllib.request.Request(
        f"{parsed.scheme}://{netloc}/api/auth/identity?nonce={query}",
        headers = {"User-Agent": _USER_AGENT, "Host": parsed.netloc},
    )
    try:
        # No redirects: a 302 could relay a real Unsloth's proof. Cap the read: still unverified.
        with urlopen_no_redirect(request, timeout = timeout) as response:
            proof = json.loads(response.read(65536).decode() or "{}").get("proof")
    except Exception:
        return False
    if not isinstance(proof, str):
        return False
    try:
        expected = storage.compute_identity_proof(nonce, ip, port)
    except Exception:
        return False
    return _hmac.compare_digest(proof, expected)


def _studio_token() -> Optional[str]:
    """Signs a JWT with the server's stored secret, since the CLI runs as the same OS user."""
    try:
        import studio.backend.core  # noqa: F401  puts studio/backend on sys.path

        from studio.backend.auth import storage
        from studio.backend.auth.authentication import create_access_token

        row = (
            storage.get_connection()
            .execute(
                "SELECT username FROM auth_user WHERE username = ?",
                (storage.DEFAULT_ADMIN_USERNAME,),
            )
            .fetchone()
        )
        return create_access_token(row[0], desktop = True) if row else None
    except Exception:
        return None


def _is_local(name: str) -> bool:
    # Mirrors Unsloth's model_identity.is_local(probe=True), minus ref: handles.
    name = name.strip()
    if name.startswith(("/", "\\", "~", ".")) or "\\" in name:
        return True
    if len(name) >= 2 and name[1] == ":" and name[0].isalpha():
        return True
    return bool(name) and os.path.exists(os.path.expanduser(name))


def _path_key(path: str) -> str:
    # Mirrors Unsloth's model_identity.path_key.
    return os.path.normcase(path).replace("\\", "/").rstrip("/")


def _local_load_path(model: str, quant: Optional[str]) -> str:
    if quant:
        base = model.removesuffix(f":{quant}")
        if base != model and _is_local(base) and not os.path.exists(model):
            return base
    return model


def _served_key(served: tuple) -> tuple:
    return _path_key(_local_load_path(*served)), (served[1] or "").lower()


def _served_label(served: tuple) -> str:
    return f"'{served[0]}' ({served[1]})" if served[1] else f"'{served[0]}'"


def chat_resident(status: Optional[dict]) -> Optional[str]:
    if not status or status.get("yours") is False:
        return None
    return status.get("model_identifier") or (
        status.get("active_model") if status.get("is_gguf") else None
    )


def chat_resident_key(status: dict) -> Optional[tuple[str, Optional[str]]]:
    if not chat_resident(status):
        return None
    key = status.get("model_identifier") or status.get("native_load_id")
    return (key, status.get("gguf_variant")) if key else None


class HttpChatBackend:
    """close() leaves the model loaded on purpose, so the next session starts instantly."""

    def __init__(self, base_url: str, token: str) -> None:
        self.image_generator: Optional[str] = None
        self._base = base_url
        self._token = token
        self.reply_hit_token_limit = False
        self.gguf_variant: Optional[str] = None
        self.supports_images = False
        self._model_id = "default"
        # (path, (checkpoint, quant)): Unsloth answers an unloaded path with whatever is loaded.
        self._watched: Optional[tuple] = None
        self._native_resident: Optional[tuple] = None

    def _request(
        self,
        method: str,
        path: str,
        payload = None,
        timeout = None,
    ):
        import json
        import urllib.request

        request = urllib.request.Request(
            self._base + path,
            data = None if payload is None else json.dumps(payload).encode(),
            headers = {
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
                "User-Agent": _USER_AGENT,
            },
            method = method,
        )
        if self.image_generator and path == "/v1/chat/completions":
            request.add_header("X-Unsloth-Events", "1")
        # No redirects: this carries a bearer token (see urlopen_no_redirect).
        return urlopen_no_redirect(request, timeout = timeout)

    def _signed_gallery_url(self, image_id: str) -> Optional[str]:
        from urllib.parse import quote

        gallery_path = f"/api/inference/images/gallery/{quote(image_id, safe = '')}"
        try:
            with self._request("GET", f"{gallery_path}/signed-url", timeout = 10) as response:
                payload = json.load(response)
        except (OSError, ValueError):
            return None
        path = payload.get("url") if isinstance(payload, dict) else None
        if isinstance(path, str) and path.startswith(f"{gallery_path}/file-signed?token="):
            return self._base + path
        return None

    def _require_image_swap_support(self) -> None:
        from urllib.error import HTTPError

        try:
            with self._request("GET", "/api/settings/chat-image-swap", timeout = 10) as response:
                settings = json.load(response)
        except HTTPError as exc:
            if exc.code != 404:
                raise typer.BadParameter(
                    f"Studio could not verify image swapping support (HTTP {exc.code}).",
                    param_hint = "--image-generator",
                ) from None
            settings = None
        except (OSError, ValueError):
            settings = None
        if not isinstance(settings, dict) or not isinstance(settings.get("enabled"), bool):
            raise typer.BadParameter(
                "This Studio server did not report chat image swapping support. Update Studio and try again.",
                param_hint = "--image-generator",
            )
        if settings.get("managed_by_env") is True and not settings["enabled"]:
            raise typer.BadParameter(
                "This Studio server has chat image swapping disabled by UNSLOTH_CHAT_IMAGE_SWAP.",
                param_hint = "--image-generator",
            )

    def _post_load(self, payload: dict):
        """Asks before loading a GGUF the server's file check flagged."""

        def load():
            # Read the whole body, not just headers: closing early discards the only in-band report of a late load failure.
            return read_json_checking_deferred_error(
                self._base + "/api/inference/load",
                self._request("POST", "/api/inference/load", payload),
            )

        try:
            return load()
        except Exception as exc:
            detail = _http_error_detail(exc)
            review = _gguf_review_of(detail)
            if review is None:
                raise RuntimeError(_http_error_text(exc, detail)) from exc
        _review_gguf_or_exit(review)
        body = {"fingerprint": review["fingerprint"]}
        self._request("POST", "/api/models/gguf-review/approve", body).close()
        return load()

    def ensure_loaded(
        self,
        model: str,
        *,
        hf_token,
        max_seq_length,
        load_in_4bit,
        tensor_parallel: bool = False,
        speculative_type: Optional[SpeculativeType] = None,
        spec_draft_n_max: Optional[int] = None,
        llama_extra_args: Optional[List[str]] = None,
        trust_remote_code: bool = False,
        require_idle: bool = False,
        expected_resident: Optional[tuple[str, Optional[str]]] = None,
    ) -> None:
        typer.echo(f"Loading {model} on the Unsloth server", err = True)
        status = self._picker_status() if expected_resident else self._inference_status()
        payload = {"model_path": model, "hf_token": hf_token}
        if max_seq_length is not None:
            payload["max_seq_length"] = max_seq_length
        if tensor_parallel is not None:
            payload["tensor_parallel"] = tensor_parallel
        if load_in_4bit is not None:
            payload["load_in_4bit"] = load_in_4bit
        if llama_extra_args:
            payload["llama_extra_args"] = llama_extra_args
        if speculative_type is not None:
            payload["speculative_type"] = speculative_type
        if spec_draft_n_max is not None:
            payload["spec_draft_n_max"] = spec_draft_n_max
        if trust_remote_code:
            payload["trust_remote_code"] = trust_remote_code
        if require_idle:
            payload["require_idle"] = True
        if expected_resident is not None:
            current = status or {}
            if (
                current.get("load_in_flight")
                or current.get("loading")
                or chat_resident_key(current) != expected_resident
            ):
                typer.echo(
                    "Studio changed while the picker was open. Run unsloth chat again.", err = True
                )
                raise typer.Exit(code = 1)
            payload["expected_resident"] = expected_resident
        resident = self._serves(model, status)
        resident_variant = (
            status.get("gguf_variant")
            if resident
            and (
                status.get("is_mlx")
                or (
                    # Managed engines serve a GGUF quant with is_gguf False.
                    (status.get("is_gguf") or status.get("engine") not in (None, "auto"))
                    and not model.lower().endswith(".gguf")
                )
            )
            else None
        )
        if resident_variant:
            payload["gguf_variant"] = resident_variant
            if expected_resident:
                from unsloth_cli.commands.start import _is_hub_model_id
                repo = model.removesuffix(f":{resident_variant}")
                payload["model_path"] = (
                    repo if _is_hub_model_id(repo) else _local_load_path(model, resident_variant)
                )
        scoped_resident = payload["model_path"] != model
        self.gguf_variant = resident_variant
        if resident:
            from unsloth_cli.commands.start import _resident_reload_payload
            payload.update(_resident_reload_payload(status, payload))
        else:
            payload["use_saved_settings"] = True
        try:
            loaded = self._post_load(payload)
        except typer.Exit:
            raise
        except Exception as exc:
            reason = _http_error_text(exc)
            _exit_if_refused_load(model, reason, trust_remote_code)
            typer.echo(f"Model load failed: {reason}", err = True)
            raise typer.Exit(code = 1)
        loaded = loaded if isinstance(loaded, dict) else {}
        if self.image_generator and (
            loaded.get("is_npu")
            or loaded.get("is_audio")
            or loaded.get("is_diffusion")
            or loaded.get("engine", "auto") != "auto"
        ):
            raise typer.BadParameter(
                "Image swapping requires a GGUF, MLX or Transformers chat model.",
                param_hint = "--image-generator",
            )
        self.supports_images = bool(loaded.get("is_vision"))
        self._model_id = (
            model
            if scoped_resident
            else self._pinned_model_id(loaded.get("model") or model, loaded, payload)
        )
        if scoped_resident and _is_local(payload["model_path"]):
            self._watched = (model, (payload["model_path"], resident_variant))
        elif _is_local(self._model_id):
            serving = self._serving(self._model_id)
            if serving and _path_key(serving[0]) == _path_key(self._model_id):
                self._watched = (self._model_id, serving)

    def _picker_status(self) -> Optional[dict]:
        status = self._inference_status()
        if (
            status
            and status.get("yours") is not False
            and not status.get("active_model")
            and not status.get("model_identifier")
            and not status.get("loading")
            and not status.get("load_in_flight")
            and status.get("serving_checkpoints")
        ):
            return self._inference_status(status["serving_checkpoints"][0])
        return status

    def _native_status(self, expected: tuple) -> Optional[dict]:
        status = self._picker_status() or {}
        if (
            status.get("loading")
            or status.get("load_in_flight")
            or status.get("model_identifier")
            or chat_resident_key(status) != expected
        ):
            return None
        return status

    def _serving(self, model_id: str) -> Optional[tuple]:
        """(checkpoint, quant) of the slot serving *model_id*, or None when status names none."""
        status = self._inference_status(model_id) or {}
        # A native (dragged-in) load reports only its label.
        checkpoint = status.get("model_identifier") or status.get("active_model")
        return (checkpoint, status.get("gguf_variant")) if checkpoint else None

    def _pinned_model_id(self, model_id: str, loaded: dict, payload: dict) -> str:
        """Name the loaded quant too: a bare repo id is answered by any quant of that repo."""
        from unsloth_cli.commands.start import _display_model_spec, _is_hub_model_id

        if not loaded.get("is_gguf"):
            return model_id
        # Ask by the load's own key: a low-disk load may serve a smaller quant than asked.
        key, variant = payload["model_path"], payload.get("gguf_variant")
        if variant and not key.endswith(f":{variant}"):
            key = f"{key}:{variant}"
        status = self._inference_status(key) or {}
        served_id = str(status.get("active_model") or "")
        # The load can echo an ownerless or differently cased id (ModelConfig.from_identifier).
        echoed = model_id if "/" in model_id else f"unsloth/{model_id}"
        if not (status.get("is_gguf") and _is_hub_model_id(served_id)):
            return model_id
        if served_id.casefold() != echoed.casefold():
            return model_id
        return _display_model_spec(served_id, status.get("gguf_variant"))

    def _inference_status(self, model: Optional[str] = None) -> Optional[dict]:
        from urllib.parse import urlencode

        query = f"?{urlencode({'model': model})}" if model else ""
        try:
            with self._request("GET", f"/api/inference/status{query}", timeout = 30) as response:
                status = json.loads(response.read())
        except Exception:
            return None
        return status if isinstance(status, dict) else None

    def _serves(self, model: str, status: Optional[dict]) -> bool:
        if not status:
            return False
        # A local load's active_model is only its basename.
        loaded = status.get("model_identifier") or status.get("active_model")
        if not loaded:
            return False
        loaded = str(loaded)
        quant = status.get("gguf_variant")
        if quant and "/" in loaded and loaded.casefold().endswith(f":{quant}".casefold()):
            loaded = loaded[: -len(quant) - 1]
        if model == status.get("model_identifier"):
            same = True
        elif os.path.exists(model):
            # Mirrors the server's _same_loaded_identifier.
            same = os.path.normcase(model) == os.path.normcase(loaded) or _ollama_link_names(
                model, status.get("model_identifier")
            )
        else:
            # The server loads an ownerless id as unsloth/<id> (ModelConfig.from_identifier).
            requested = model if "/" in model else f"unsloth/{model}"
            same = requested.casefold() == loaded.casefold()
        return same

    def stream(
        self,
        messages: list,
        *,
        system_prompt: str,
        temperature: Optional[float],
        top_p: Optional[float],
        top_k: Optional[int],
        max_new_tokens: Optional[int],
        repetition_penalty: Optional[float],
        enable_thinking: bool,
        use_adapter: Optional[bool] = None,
    ):
        import json
        import urllib.error

        if self._watched:
            path, loaded = self._watched
            serving = self._serving(path)
            if serving and _served_key(serving) != _served_key(loaded):
                raise RuntimeError(
                    f"The model '{path}' is no longer loaded: the Unsloth server now serves "
                    f"{_served_label(serving)}, not {_served_label(loaded)}. Rerun the command, "
                    "or load it again in Unsloth Studio."
                )
        if self._native_resident and not self._native_status(self._native_resident):
            raise RuntimeError("The loaded model changed. Run unsloth chat again.")
        msgs = list(messages)
        if system_prompt:
            msgs = [{"role": "system", "content": system_prompt}, *msgs]
        body = {
            **(
                {"expected_native_load_id": self._native_resident[0]}
                if self._native_resident
                else {"model": self._model_id}
            ),
            "messages": msgs,
            "stream": True,
            "enable_thinking": enable_thinking,
        }
        if self.image_generator:
            body.update(
                enable_tools = True,
                enabled_tools = ["generate_image"],
                image_generator = self.image_generator,
                max_tool_calls_per_message = 1,
                parallel_tool_calls = False,
                permission_mode = "off",
            )
        sampling = dict(
            temperature = temperature,
            top_p = top_p,
            top_k = top_k,
            repetition_penalty = repetition_penalty,
        )
        body.update({key: value for key, value in sampling.items() if value is not None})
        if max_new_tokens is not None:
            body["max_tokens"] = max_new_tokens
        if use_adapter is not None:
            body["use_adapter"] = use_adapter
        try:
            resp = self._request("POST", "/v1/chat/completions", body)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(_http_error_text(exc)) from None

        self.reply_hit_token_limit = False

        def whole(text):
            # An emoji can arrive as lone surrogate halves across deltas.
            if text and "\ud800" <= text[-1] <= "\udbff":
                text = text[:-1]
            return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")

        def cumulative():
            # Accumulate SSE deltas into the full-text-so-far form; re-wrap delta.reasoning_content in think tags for visible_text.
            text = ""
            answer = ""
            thinking = False
            saw_finish = False
            with resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        return
                    try:
                        parsed = json.loads(data)
                    except ValueError:
                        continue
                    if (
                        self.image_generator
                        and parsed.get("type") == "tool_end"
                        and parsed.get("tool_name") == "generate_image"
                    ):
                        result = str(parsed.get("result", ""))
                        if result.startswith("Error:"):
                            typer.echo(result, err = True)
                        for line in result.splitlines():
                            if line.startswith("__FILES__:"):
                                for file in json.loads(line.removeprefix("__FILES__:")):
                                    image_id = file.get("gallery_image_id")
                                    if isinstance(image_id, str) and image_id:
                                        url = self._signed_gallery_url(image_id)
                                        receipt = f"Saved gallery image {image_id}"
                                        typer.echo(
                                            f"{receipt} at {url}"
                                            if url
                                            else f"{receipt}. Open the Studio Images gallery.",
                                            err = True,
                                        )
                    if "error" in parsed:
                        raise RuntimeError(
                            f"Server error: {parsed['error'].get('message', 'Unknown server error')}"
                        )
                    try:
                        choice = parsed["choices"][0]
                    except (KeyError, IndexError):
                        continue
                    # Read before the delta: the finish-reason chunk may carry no content.
                    if choice.get("finish_reason") is not None:
                        saw_finish = True
                        self.reply_hit_token_limit = choice["finish_reason"] == "length"
                    try:
                        reasoning = choice["delta"].get("reasoning_content")
                        delta = choice["delta"].get("content")
                    except (KeyError, AttributeError, TypeError):
                        continue
                    if reasoning:
                        if not thinking:
                            text += _THINK_OPEN
                            thinking = True
                        text += reasoning
                    if delta and thinking:
                        text += "</think>"
                        thinking = False
                    if not (reasoning or delta):
                        continue
                    text += delta or ""
                    answer += delta or ""
                    yield _Reply(whole(text), whole(answer))
            if not saw_finish:
                raise RuntimeError("Stream ended before the reply completed.")

        return cumulative()

    def close(self) -> None:
        pass


def server_load_opts(ctx, load_opts: dict) -> dict:
    """Drop untyped load options: a resident model keeps its settings, else saved ones apply."""
    opts = dict(load_opts)
    for name in ("load_in_4bit", "max_seq_length", "tensor_parallel"):
        source = ctx.get_parameter_source(name)
        if source is None or source.name != "COMMANDLINE":
            opts[name] = None
    return opts


def _ollama_link_names(path: str, identifier) -> bool:
    if not str(identifier or "").startswith("ollama-manifest:"):
        return False
    try:
        from hub.services.models.ollama import ollama_manifest_ref_for_path
        return ollama_manifest_ref_for_path(path) == identifier
    except (ImportError, OSError, ValueError):
        return False


def connect_studio_server(
    model: str,
    *,
    hf_token,
    max_seq_length,
    load_in_4bit,
    tensor_parallel: bool = False,
    speculative_type: Optional[SpeculativeType] = None,
    spec_draft_n_max: Optional[int] = None,
    llama_extra_args: Optional[List[str]] = None,
    trust_remote_code: bool = False,
    image_generator: Optional[str] = None,
    require_idle: bool = False,
    expected_resident: Optional[tuple[str, Optional[str]]] = None,
    attach_native: bool = False,
    base_url: Optional[str] = None,
):
    """Backend on a running Unsloth server, or None (caller loads locally).

    *base_url* is find_studio_server()'s answer when the caller has it, "" for no server."""
    if base_url is None:
        base_url = find_studio_server()
    if not base_url:
        return None

    # Explicit UNSLOTH_STUDIO_URL we cannot safely attach to fails loudly; local discovery falls back.
    explicit = bool(os.environ.get("UNSLOTH_STUDIO_URL"))

    def _refuse(reason: str):
        if not explicit:
            return None
        typer.echo(
            f"Can't attach to the Unsloth server at {base_url}: {reason} Run Unsloth "
            "on this machine, or unset UNSLOTH_STUDIO_URL to load the model locally.",
            err = True,
        )
        raise typer.Exit(code = 1)

    # Only hand the self-issued JWT to loopback: a remote URL is unverified.
    if not is_loopback_url(base_url):
        return _refuse(
            "it isn't a local Unsloth, so a self-issued token can't "
            "authenticate to it and must not be sent to it."
        )
    # Confirm the loopback responder is really our Unsloth (not a port squatter).
    if not verify_studio_identity(base_url):
        return _refuse(
            "its identity couldn't be verified (it may be running as a "
            "different OS user, or another process took the port)."
        )
    token = _studio_token()
    if not token:
        return _refuse("couldn't self-issue an Unsloth token (is Unsloth set up here?).")
    backend = HttpChatBackend(base_url, token)
    if image_generator:
        backend._require_image_swap_support()
        backend.image_generator = image_generator
    if attach_native:
        status = backend._native_status(expected_resident) if expected_resident else None
        if not status:
            typer.echo(
                "Studio changed while the picker was open. Run unsloth chat again.", err = True
            )
            raise typer.Exit(code = 1)
        backend._native_resident = expected_resident
        backend.gguf_variant = status.get("gguf_variant")
        backend.supports_images = bool(status.get("is_vision"))
        return backend
    from unsloth_cli._npu import npu_model_path, prepare_npu_model

    npu_path = npu_model_path(model)
    if npu_path:
        try:
            model = prepare_npu_model(
                lambda method, path, payload, timeout: backend._request(
                    method, path, payload, timeout = timeout
                ),
                npu_path,
                lambda line: typer.echo(line, err = True),
            )
        except RuntimeError as exc:
            typer.echo(f"Error: {exc}", err = True)
            raise typer.Exit(code = 1)
    backend.ensure_loaded(
        model,
        hf_token = hf_token,
        max_seq_length = max_seq_length,
        load_in_4bit = load_in_4bit,
        tensor_parallel = tensor_parallel,
        speculative_type = speculative_type,
        spec_draft_n_max = spec_draft_n_max,
        llama_extra_args = llama_extra_args,
        trust_remote_code = trust_remote_code,
        require_idle = require_idle,
        expected_resident = expected_resident,
    )
    return backend


def chat_serves_gguf(status: dict) -> bool:
    # Managed engines report is_gguf False and need no local llama-server.
    return bool(
        status.get("is_gguf")
        or (status.get("gguf_variant") and status.get("engine") not in (None, "auto"))
    )


def find_server_and_warm_gguf(model: str) -> tuple[str, Optional[SimpleNamespace]]:
    """(server or "", *model*'s config when that server already has this Hub GGUF loaded).

    Saves asking the Hub what the server knows; every other model still gets a None config."""
    from unsloth_cli.commands.start import _is_hub_model_id
    from unsloth_cli.commands.studio import _split_repo_variant

    base = find_studio_server() or ""
    repo, wanted = _split_repo_variant(model)
    if not base or os.path.exists(model) or not _is_hub_model_id(repo):
        return base, None
    status = studio_chat_status(base) or {}
    quant = status.get("gguf_variant")
    loaded = (status.get("model_identifier") or "").removesuffix(f":{quant}")
    if (
        not (quant and chat_resident(status) and chat_serves_gguf(status))
        or status.get("loading")
        or status.get("load_in_flight")
        or repo.casefold() != loaded.casefold()
        or wanted not in (None, quant)
    ):
        return base, None
    return base, SimpleNamespace(
        display_name = f"{loaded.rsplit('/', 1)[-1]} ({quant})",
        is_gguf = True,
        is_lora = False,
        gguf_variant = quant,
        unresolved = True,
    )


def studio_chat_status(base: Optional[str] = None) -> Optional[dict]:
    base = base or find_studio_server()
    if not base or not is_loopback_url(base) or not verify_studio_identity(base):
        return None
    token = _studio_token()
    return HttpChatBackend(base, token)._picker_status() if token else None
