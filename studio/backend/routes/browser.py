# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""In-app browser: pages fetched with an SSRF guard, rendered in an opaque-origin /frame sandbox."""

from __future__ import annotations

import asyncio
import base64
import bisect
import codecs
import hashlib
import hmac
import html as _html
import json
import re
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Literal, Optional
from urllib.parse import quote, unquote, urljoin, urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response
from pydantic import Field

from auth.authentication import get_current_subject
from core.inference.tools import (
    _USER_AGENTS,
    _WHATWG_CHARSET_CODECS,
    _fetch_url_raw,
    _normalize_url_scheme,
    _sniff_meta_charset,
)
from core.inference.web_access_policy import normalize_domain
from loggers import get_logger
from utils import browser_blocklists
from utils.account_context import current_account
from utils.lazy_model import BaseModel
from routes.browser_cookies import (
    clear_cookies,
    cookie_header,
    set_page_cookie,
    site_cookie_state,
    store_cookies,
)
from routes.browser_blocking import BROWSER_BLOCKED_ELEMENTS_JS, BROWSER_BLOCKING_JS
from routes.browser_network import BROWSER_NETWORK_JS

# same embedders as the canvas shell.
from routes.inference import _ARTIFACT_PREVIEW_FRAME_ANCESTORS as _FRAME_ANCESTORS

logger = get_logger(__name__)

router = APIRouter()

BROWSER_FRAME_PATH = "/api/browser/frame"
BROWSER_PRINT_PATH = "/api/browser/print"
KIND_HEADER = "X-Unsloth-Browser-Kind"
URL_HEADER = "X-Unsloth-Browser-Url"
NAME_HEADER = "X-Unsloth-Browser-Filename"
ATTACHMENT_HEADER = "X-Unsloth-Browser-Attachment"
EXPOSED_HEADERS = (KIND_HEADER, URL_HEADER, NAME_HEADER, ATTACHMENT_HEADER)

_MAX_BROWSER_FETCH_BYTES = 50 * 1024 * 1024
# HTML goes into srcdoc and the page cache; more would stall the renderer.
_MAX_BROWSER_HTML_BYTES = 10 * 1024 * 1024
_FETCH_TIMEOUT_S = 25
_SIZE_LIMIT_RE = re.compile(r"exceeds the (\d+) byte limit")
_MAX_REFRESH_DELAY_S = 10
_HOST_UA_PLATFORM = {"win32": "Windows NT", "darwin": "Macintosh"}.get(sys.platform, "X11; Linux")
_DEFAULT_BROWSER_UA = next(
    agent for agent in _USER_AGENTS if _HOST_UA_PLATFORM in agent and "Chrome/" in agent
)
_BROWSER_UA_RE = re.compile(
    r"Mozilla/5\.0 \([ -~]*?(?:\b(?:Chrome|Firefox|CriOS|FxiOS|EdgiOS)/\d|\bVersion/\d[\d.]* (?:Mobile/\w+ )?Safari/)[ -~]*",
    re.ASCII,
)
_HTML_TYPES = frozenset({"text/html", "application/xhtml+xml"})
# Own pool, so slow sites can't starve chat inference's default executor.
_FETCH_POOL = ThreadPoolExecutor(max_workers = 8, thread_name_prefix = "browser-fetch")
_DISCONNECT_POLL_S = 0.25
# Pages' requests to their own sites (/request); a pool of their own, so a busy page can't hold up page loads.
_REQUEST_POOL = ThreadPoolExecutor(max_workers = 8, thread_name_prefix = "browser-request")
# Slots are held until the worker ends, even after a disconnect, bounding queued bodies.
_PAGE_REQUEST_SLOTS = threading.BoundedSemaphore(64)
# The same bound for page loads: each queued fetch keeps its request (up to a 1 MB body).
_FETCH_SLOTS = threading.BoundedSemaphore(64)
_MAX_PAGE_REQUEST_BODY = 1024 * 1024
_MAX_PAGE_RESPONSE_BYTES = 10 * 1024 * 1024
_HEADER_NAME_RE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]{1,256}")
# Fetch's forbidden methods and request headers: no page can send them, so neither does this.
_FORBIDDEN_METHODS = frozenset({"CONNECT", "TRACE", "TRACK"})
_FORBIDDEN_REQUEST_HEADERS = frozenset(
    "accept-charset accept-encoding access-control-request-headers access-control-request-method "
    "connection content-length cookie cookie2 date dnt expect host keep-alive origin referer "
    "set-cookie te trailer transfer-encoding upgrade user-agent via".split()
)
# Fetch drops these, and the request's Origin, when a redirect turns a write into a bodiless GET.
_REQUEST_BODY_HEADERS = frozenset(
    "content-encoding content-language content-location content-type".split()
)
# What a page reads of a CORS response besides the headers it names in Access-Control-Expose-Headers.
_CORS_SAFELISTED_RESPONSE_HEADERS = frozenset(
    "cache-control content-language content-length content-type expires last-modified pragma".split()
)
# Content-Length and Content-Encoding stay: browsers show them with a decoded body too.
_HIDDEN_RESPONSE_HEADERS = frozenset(
    "set-cookie set-cookie2 connection keep-alive proxy-connection te trailer transfer-encoding upgrade".split()
)

# Quoted values are bounded and a bare "<" ends a tag, so stripping stays linear on hostile pages.
_TAG_BODY = r"""(?:[^<>"']|"[^"]{0,4096}"|'[^']{0,4096}')*>"""
_BASE_TAG_RE = re.compile(r"<base\b" + _TAG_BODY, re.IGNORECASE)
_ATTR_HREF_RE = re.compile(r"""\bhref\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""", re.IGNORECASE)
_BASE_OR_META_TAG_RE = re.compile(r"<(?:base|meta)\b" + _TAG_BODY, re.IGNORECASE)
_HTTP_EQUIV_RE = re.compile(r"""\bhttp-equiv\s*=\s*["']?([\w-]+)""", re.IGNORECASE)
_CONTENT_ATTR_RE = re.compile(
    r"""\bcontent\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'<>]{1,4096}))""", re.IGNORECASE
)
_REFRESH_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*(?:[;,]\s*(?:url\s*=\s*)?['\"]?([^'\"]*)['\"]?)?", re.IGNORECASE
)
# The sandbox's opaque origin fails CORS module loads: self-contained modules are inlined, ones with imports keep src.
_MODULE_SCRIPT_RE = re.compile(r"<script\b" + _TAG_BODY + r"\s*</script\s*>", re.IGNORECASE)
# One start-tag attribute; quoted values are skipped whole so a name inside a value isn't matched.
_TAG_ATTR_RE = re.compile(r"""([^\s/>][^\s/>=]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]*)))?|/""")
_FETCH_ATTRS = frozenset({"src", "integrity", "crossorigin"})
# Imports resolve against the module URL. "/" after import may start a comment; after from it may be division (keeping the tag is the safe side).
_MODULE_IMPORT_RE = re.compile(r"""(?<![\w$.])(?:import\b\s*[{*("'`\w$./]|from\s*["'`/])""")
_MAX_AGE_RE = re.compile(r"(?:^|[\s,])(s-maxage|max-age)\s*=\s*\"?(\d{1,10})", re.IGNORECASE)
_SCRIPT_OPEN_RE = re.compile(r"<script", re.IGNORECASE)
# Text, not markup: comments, raw-text/RCDATA/noscript/template content, and other tags' attribute values.
_INERT_START_RE = re.compile(
    # A tag-name end, not \b: <title-bar> and <template-card> are custom elements, not raw-text ones.
    r"<!--|<(script|style|textarea|title|xmp|iframe|noembed|noframes|noscript|plaintext|template)(?=[\s/>])"
    + _TAG_BODY
    # The body takes the name too: a separate overlapping name pattern made unclosed "<abbb..." quadratic.
    + r"|<[a-z]"
    + _TAG_BODY,
    re.IGNORECASE,
)
_TEMPLATE_CLOSE_RE = re.compile(r"</template(?=[\s/>])", re.IGNORECASE)
# Inside a template: close, nested open, comment/raw-text, or any whole tag (so "<script>" in an attribute is not one).
_TEMPLATE_SCAN_RE = re.compile(
    r"<!--|</template(?=[\s/>])"
    r"|<(template|script|style|textarea|title|xmp|iframe|noembed|noframes|noscript|plaintext)(?=[\s/>])"
    + _TAG_BODY
    + r"|</?[a-z]"
    + _TAG_BODY,
    re.IGNORECASE,
)
_CLOSING_TAG_RES = {
    name: re.compile(rf"</{name}(?=[\s/>])", re.IGNORECASE)
    for name in (
        "script",
        "style",
        "textarea",
        "title",
        "xmp",
        "iframe",
        "noembed",
        "noframes",
        "noscript",
    )
}
# The JavaScript MIME types a module script may be served as (WHATWG MIME Sniffing).
_JS_TYPES = frozenset(
    "application/ecmascript application/javascript application/x-ecmascript "
    "application/x-javascript text/ecmascript text/javascript text/javascript1.0 "
    "text/javascript1.1 text/javascript1.2 text/javascript1.3 text/javascript1.4 "
    "text/javascript1.5 text/jscript text/livescript text/x-ecmascript text/x-javascript".split()
)
# Strongest last, for Subresource Integrity's "strongest algorithm wins".
_SRI_ALGORITHMS = ("sha256", "sha384", "sha512")
_MAX_INLINED_MODULES = 6
_MAX_MODULE_BYTES = 2 * 1024 * 1024
_MODULE_TIMEOUT_S = 8
# Separate from _FETCH_POOL, whose workers wait on these.
_MODULE_POOL = ThreadPoolExecutor(max_workers = 4, thread_name_prefix = "browser-module")
# Keyed by user agent too; cached only while fresh, failures never.
_MODULE_CACHE: "OrderedDict[tuple[str, str, bool, str], tuple[float, Optional[str]]]" = (
    OrderedDict()
)
_MODULE_CACHE_LOCK = threading.Lock()
_MODULE_CACHE_TTL_S = 600
_MODULE_CACHE_ENTRIES = 128
_MODULE_CACHE_CHARS = 16 * 1024 * 1024
_module_cache_chars = 0

# https only: http could reach local services. The sandbox (no allow-same-origin) isolates pages.
_FRAME_CSP = (
    "default-src https: data: blob:; "
    "script-src 'unsafe-inline' 'unsafe-eval' https: data: blob:; "
    "style-src 'unsafe-inline' https: data: blob:; "
    "img-src https: data: blob:; "
    "font-src https: data: blob:; "
    "media-src https: data: blob:; "
    "connect-src https: wss: data: blob:; "
    "worker-src https: blob:; "
    "frame-src https: data: blob:; "
    "object-src 'none'; "
    "base-uri http: https:; "
    "form-action 'none'; "
    f"frame-ancestors {_FRAME_ANCESTORS}; "
    "upgrade-insecure-requests; "
    "sandbox allow-scripts allow-forms; "
    # The shell is served from loopback; don't let that exempt pages from local network checks.
    "treat-as-public-address"
)

# Opaque origins throw on storage and cookies: these keep a site's data in the panel (page-storage.ts) for the session.
_PAGE_STORAGE_JS = r"""
        // Past the panel's quota (page-storage.ts) a value stays in this page only.
        const kept = (key, value) => key.length + value.length <= 131072;
        // Numbered so the panel's echo of an older write can't undo a newer one still on its way.
        let writes = 0;
        const sync = (area, key, value, sameSite) => {
          const seq = ++writes;
          const store = pageStores[area];
          if (key === null) {
            store.clearedAt = seq;
            store.latest.clear();
          } else store.latest.set(key, seq);
          post({
            type: "storage", area, key, url: pageUrl, seq,
            value: key !== null && value !== null && kept(key, value) ? value : null,
            ...(sameSite && { sameSite }),
          });
        };
        const pageStores = {};
        const pageStore = (area) => {
          const data = new Map(cfg.storage?.[area] || []);
          const store = {
            data,
            latest: new Map(),
            acked: new Map(),
            clearedAt: 0,
            clearAcked: 0,
            set: (key, value, sameSite) => {
              data.set(key, value);
              sync(area, key, value, sameSite);
            },
            // Always sent: another tab may have written the key since this page loaded.
            remove: (key) => {
              data.delete(key);
              sync(area, key, null);
            },
            clear: () => {
              data.clear();
              sync(area, null, null);
            },
          };
          pageStores[area] = store;
          return store;
        };
        const text = (value) => value === null || typeof value === "string";
        const storages = {};
        window.addEventListener("message", (event) => {
          const data = event.data;
          if (event.source !== parent || !data || data.type !== "unsloth:browser-command") return;
          // Clearing browsing data empties the open page's copy too. The clear is sent back after any write
          // still on its way to the panel, so that write can't refill the cleared store.
          if (data.command === "clearStorage") {
            for (const [area, store] of Object.entries(pageStores)) {
              store.data.clear();
              sync(area, null, null);
            }
          }
          // Another open page of this site changed its data, as other tabs do in a browser.
          else if (data.command === "storageSync" && (data.area === "local" || data.area === "cookie") && text(data.key) && text(data.value)) {
            const store = pageStores[data.area];
            if (!store) return;
            if (data.area === "cookie" && data.value !== null) { cfg.siteCookies = true; cfg.cookieWrites++; }
            // This page's write or clear of the key is still on its way: its own echo settles the key.
            const pending = (key) =>
              store.clearedAt > store.clearAcked || (key !== null && (store.latest.get(key) ?? 0) > (store.acked.get(key) ?? 0));
            const oldValue = data.key === null ? null : (store.data.get(data.key) ?? null);
            if (data.own === true) {
              const seq = Number(data.seq) || 0;
              if (data.key === null) store.clearAcked = Math.max(store.clearAcked, seq);
              else store.acked.set(data.key, Math.max(store.acked.get(data.key) ?? 0, seq));
              // Refused by the panel's quota: the value stays in this page only.
              if (data.refused === true) return;
              if (store.clearedAt > seq || (data.key !== null && (store.latest.get(data.key) ?? 0) > seq)) return;
              if (data.key === null) {
                // Keys written after the clear stay.
                for (const key of Array.from(store.data.keys())) if ((store.latest.get(key) ?? 0) <= seq) store.data.delete(key);
                return;
              }
              if (data.value === null && oldValue !== null && !kept(data.key, oldValue)) return;
            } else if (data.key === null ? Array.from(store.data.keys()).some(pending) : pending(data.key)) {
              if (data.key !== null) return;
              for (const key of Array.from(store.data.keys())) if (!pending(key)) store.data.delete(key);
              return;
            }
            // Like a browser, a write that changes nothing fires no event (two pages could echo it forever).
            if (data.key === null ? !store.data.size : oldValue === data.value) return;
            if (data.key === null) store.data.clear();
            else if (data.value === null) store.data.delete(data.key);
            else store.data.set(data.key, data.value);
            // This page's own write, coming back in order to settle a race with another page: no event.
            if (data.area === "local" && data.own !== true) {
              try {
                const url = typeof data.url === "string" ? data.url : "";
                const change = new StorageEvent("storage", { key: data.key, oldValue, newValue: data.value, url });
                // The init dictionary only takes a real Storage, so sites' `storageArea === localStorage` checks need this.
                Object.defineProperty(change, "storageArea", { value: storages.local });
                window.dispatchEvent(change);
              } catch {}
            }
          }
        });
        for (const [name, area] of [["localStorage", "local"], ["sessionStorage", "session"]]) {
          try { void window[name]; } catch {
            const store = pageStore(area);
            const methods = {
              get length() { return store.data.size; },
              key: (i) => Array.from(store.data.keys())[i] ?? null,
              getItem: (k) => store.data.get(String(k)) ?? null,
              setItem: (k, v) => store.set(String(k), String(v)),
              removeItem: (k) => store.remove(String(k)),
              clear: store.clear,
              [Symbol.toStringTag]: "Storage",
            };
            // Keys are properties too, as on Storage: sites read and write localStorage.theme.
            const named = (key) => typeof key === "string" && !(key in methods) && store.data.has(key);
            const storage = new Proxy(Object.create(methods), {
              get: (_, key) => (named(key) ? store.data.get(key) : Reflect.get(methods, key)),
              set: (_, key, value) => {
                if (typeof key === "string") store.set(key, String(value));
                return true;
              },
              has: (_, key) => named(key) || key in methods,
              deleteProperty: (_, key) => {
                if (named(key)) store.remove(key);
                return true;
              },
              ownKeys: () => Array.from(store.data.keys()),
              getOwnPropertyDescriptor: (_, key) =>
                named(key) ? { value: store.data.get(key), writable: true, enumerable: true, configurable: true } : undefined,
            });
            storages[area] = storage;
            try { Object.defineProperty(window, name, { value: storage, configurable: true }); } catch {}
          }
        }
        // Keyed "<name>=<path>" (a name has no "="), valued "<deadline>|<value>": a cookie keeps its
        // path and its Max-Age or Expires across pages.
        const cookies = pageStore("cookie");
        const pagePath = () => {
          try { return new URL(pageUrl).pathname; } catch { return "/"; }
        };
        const defaultPath = (path) => (path.startsWith("/") && path.lastIndexOf("/") > 0 ? path.slice(0, path.lastIndexOf("/")) : "/");
        const pathMatch = (scope, path) =>
          path === scope || (path.startsWith(scope) && (scope.endsWith("/") || path[scope.length] === "/"));
        const setCookie = (raw) => {
          const [pair, ...attributes] = String(raw).split(";");
          const at = pair.indexOf("=");
          const name = at < 0 ? "" : pair.slice(0, at).trim();
          const value = (at < 0 ? pair : pair.slice(at + 1)).trim();
          if ((!name && !value) || name.length + value.length > 4096) return;
          let maxAge = null, expires = null, path = null, domain = "", sameSite = null, secure = false;
          for (const attribute of attributes) {
            const eq = attribute.indexOf("=");
            const key = (eq < 0 ? attribute : attribute.slice(0, eq)).trim().toLowerCase();
            const setting = eq < 0 ? "" : attribute.slice(eq + 1).trim();
            if (key === "max-age" && /^-?\d+$/.test(setting)) maxAge = Number(setting);
            else if (key === "expires") expires = Date.parse(setting);
            else if (key === "path" && setting.startsWith("/")) path = setting;
            else if (key === "domain") domain = setting.replace(/^\./, "").toLowerCase();
            else if (key === "secure") secure = true;
            else if (key === "samesite") sameSite = ["strict", "lax", "none"].includes(setting.toLowerCase()) ? setting.toLowerCase() : null;
          }
          // A browser ignores SameSite=None without Secure, and Secure from an http page (rfc6265bis 5.7).
          if (sameSite === "none" && (!secure || !/^https:/i.test(pageUrl))) return;
          if (domain) {
            let host = "";
            try { host = new URL(pageUrl).hostname; } catch {}
            // A browser refuses a Domain the page isn't on; one it is on still stays with this site only.
            if (host !== domain && !host.endsWith("." + domain)) return;
          }
          const id = name + "=" + (path ?? defaultPath(pagePath()));
          const deadline = maxAge !== null ? Date.now() + maxAge * 1000 : expires !== null && !Number.isNaN(expires) ? expires : null;
          if (deadline !== null && deadline <= Date.now()) cookies.remove(id);
          else {
            cookies.set(id, (deadline ?? "") + "|" + value, sameSite);
            cfg.siteCookies = true;
            cfg.cookieWrites++;
          }
        };
        const liveCookies = () => {
          const path = pagePath();
          const live = [];
          for (const [id, stored] of cookies.data) {
            const at = stored.indexOf("|");
            if (at > 0 && Number(stored.slice(0, at)) <= Date.now()) {
              cookies.remove(id);
              continue;
            }
            const eq = id.indexOf("=");
            const scope = id.slice(eq + 1);
            if (pathMatch(scope, path)) live.push([scope.length, eq ? id.slice(0, eq) + "=" + stored.slice(at + 1) : stored.slice(at + 1)]);
          }
          // Longer paths first, as browsers order them.
          return live.sort((a, b) => b[0] - a[0]).map(([, cookie]) => cookie).join("; ");
        };
        try {
          Object.defineProperty(document, "cookie", {
            get: liveCookies,
            set: setCookie,
            configurable: true,
          });
        } catch {}
"""

# Page is a srcdoc child; the shell then sets frame-src 'none' so it can't be navigated.
_FRAME_HTML = r"""<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <style>
      html, body { margin: 0; height: 100%; overflow: hidden; }
      iframe { display: block; width: 100%; height: 100%; border: 0; }
    </style>
  </head>
  <body>
    <script>
      /* BROWSER_BLOCKING_JS */
      const boot = (cfg, blocking) => {
        const inputChannel = new MessageChannel();
        const edited = inputChannel.port1.postMessage.bind(inputChannel.port1);
        parent.postMessage({ source: "unsloth-browser-input" }, "*", [inputChannel.port2]);
        // Captured before the page's scripts run, so they can't swap it.
        const compile = Function;
        // about:srcdoc has an opaque origin, and data: and blob: URLs share it.
        const shellOrigin = location.origin === "null" ? null : location.origin;
        let pageUrl = cfg.url || location.href;
        // Without a <base> of its own a document's base is its URL, so the shell's follows the router:
        // relative links and requests after a pushState resolve as in a browser.
        const routedBase = cfg.url && !cfg.ownBase ? document.querySelector("base") : null;
        // React empties the document, <base> included, when it renders over a page it can't hydrate: put it back.
        const shellBase = document.querySelector("base");
        const baseObserver = new MutationObserver(() => {
          if (!shellBase.isConnected) document.head?.prepend(shellBase);
          watchBase();
        });
        // Not the subtree, which fires on every DOM change; <html> and <head> may be new ones.
        const watchBase = () => {
          for (const node of [document, document.documentElement, document.head]) {
            if (node) baseObserver.observe(node, { childList: true });
          }
        };
        if (shellBase) watchBase();
        let scrollTimer = 0;
        const post = (message) => {
          if (scrollTimer && message.type === "navigate") reportScroll();
          parent.postMessage({ source: "unsloth-browser", ...message }, "*");
        };
        const reportScroll = () => {
          clearTimeout(scrollTimer);
          scrollTimer = 0;
          post({ type: "scroll", x: scrollX, y: scrollY });
        };
        // URLs built from location point at this shell; map them to the page's site.
        const toPage = (url) => {
          // vue-router joins location.protocol, "//" and location.host, which gives "about:///path" here.
          if (cfg.url && /^about:\/\/\//.test(url.href)) return new URL(new URL(pageUrl).origin + url.href.slice(8)).href;
          if (!cfg.url || url.origin !== shellOrigin) return url.href;
          return new URL(url.pathname + url.search + url.hash, pageUrl).href;
        };
        // Routers resolve paths against location.href or location.origin, which throw here ("about:srcdoc", "null").
        if (cfg.url) {
          const NativeURL = URL;
          window.URL = new Proxy(NativeURL, {
            construct(target, args, newTarget) {
              const base = args.length > 1 ? String(args[1]) : "";
              if (base === "null") args = [args[0], new NativeURL(pageUrl).origin];
              else if (/^about:srcdoc(?=[?#]|$)/.test(base)) args = [args[0], pageUrl];
              else if (args.length === 1 && args[0] === "null") args = [new NativeURL(pageUrl).origin];
              return Reflect.construct(target, args, newTarget);
            },
          });
        }
        const resolve = (href) => {
          try { return toPage(new URL(href, document.baseURI)); } catch { return null; }
        };
        addEventListener("scroll", () => { scrollTimer ||= setTimeout(reportScroll, 200); }, { passive: true });
        const samePage = (url) => {
          const a = new URL(url), b = new URL(pageUrl);
          return a.origin === b.origin && a.pathname === b.pathname && a.search === b.search;
        };
        // Best effort: give routers the page's path. Chromium refuses this for opaque origins.
        const originalReplace = history.replaceState;
        const shellPath = (url) => {
          if (!cfg.url) return undefined;
          try {
            const target = new URL(url);
            if (target.origin !== new URL(cfg.url).origin) return undefined;
            return target.pathname + target.search + target.hash;
          } catch { return undefined; }
        };
        try { originalReplace.call(history, history.state, "", shellPath(pageUrl)); } catch {}
        const scrollToHash = (hash) => {
          const id = decodeURIComponent(hash.replace(/^#/, ""));
          if (!id) { window.scrollTo(0, 0); return; }
          const target = document.getElementById(id) || document.getElementsByName(id)[0];
          target?.scrollIntoView();
        };
        // An in-page jump: a Back step that scrolls, with its fragment in the address bar.
        const followHash = (hash) => {
          const from = pageUrl;
          try {
            const next = new URL(pageUrl);
            next.hash = hash;
            if (next.href !== pageUrl) pushRoute(null, "", next.href);
          } catch {}
          scrollToHash(hash);
          tellHashChange(from);
        };
        const navigate = (raw, newTab, background) => {
          const url = resolve(raw);
          if (!url) return;
          if (/^(?:blob|data):/i.test(url)) { fileAt(url, "").then((file) => file && post({ type: "download", ...file })); return; }
          if (!/^https?:/i.test(url)) { post({ type: "external", url }); return; }
          if (!newTab && samePage(url) && new URL(url).hash) { followHash(new URL(url).hash); return; }
          // Relative links in a local file can't be reached.
          if (!cfg.url && new URL(url).origin === shellOrigin) return;
          post({ type: "navigate", url, newTab: Boolean(newTab), background: Boolean(background) });
        };
        /* PAGE_STORAGE_JS */
        let refused = false;
        const tellRefused = () => {
          if (refused) return;
          refused = true;
          post({ type: "needsBrowser" });
        };
        // Only IndexedDB's refusals: a refused service worker or cache rarely breaks a page.
        const refusals = new WeakSet();
        // Other sites' scripts report errors as "Script error." with no error, so IndexedDB's is noted as thrown.
        let indexedDbThrew = false;
        const refusedByIndexedDb = (error) => {
          if (error?.name !== "SecurityError") return false;
          refusals.add(error);
          return true;
        };
        for (const name of ["open", "deleteDatabase", "databases"]) {
          const original = IDBFactory.prototype[name];
          if (typeof original !== "function") continue;
          IDBFactory.prototype[name] = function (...args) {
            try {
              const result = original.apply(this, args);
              return name === "databases" ? result.catch((error) => { refusedByIndexedDb(error); throw error; }) : result;
            } catch (error) {
              if (refusedByIndexedDb(error)) {
                indexedDbThrew = true;
                setTimeout(() => { indexedDbThrew = false; });
              }
              throw error;
            }
          };
        }
        window.addEventListener("error", (event) => { if (event.error ? refusals.has(event.error) : indexedDbThrew) tellRefused(); });
        window.addEventListener("unhandledrejection", (event) => { if (refusals.has(event.reason)) tellRefused(); });
        for (const type of ["fullscreenerror", "webkitfullscreenerror"]) {
          document.addEventListener(type, () => { if (!document.fullscreenEnabled) tellRefused(); }, true);
        }
        /* BROWSER_BLOCKED_ELEMENTS_JS */
        /* BROWSER_NETWORK_JS */
        const shellPathname = location.pathname;
        // Throttle to 200 ms: some sites replaceState per scroll.
        let reportedUrl = pageUrl;
        let urlTimer = 0;
        let pushed = false;
        const sendUrl = () => {
          clearTimeout(urlTimer);
          urlTimer = 0;
          if (pageUrl === reportedUrl) return;
          reportedUrl = pageUrl;
          post({ type: "url", url: pageUrl, pushed });
          pushed = false;
        };
        const reportUrl = () => { urlTimer ||= setTimeout(sendUrl, 200); };
        const setRoute = (state, title, next) => {
          try { originalReplace.call(history, state, title, next ? shellPath(next) : undefined); }
          catch {
            // An opaque frame keeps its URL; carry the fragment, which hash routers read.
            try { originalReplace.call(history, state, title, location.href.split("#")[0] + new URL(next).hash); }
            catch { originalReplace.call(history, state, title); }
          }
          if (next) {
            if (!samePage(next)) edited(false);
            pageUrl = next;
            routedBase?.setAttribute("href", pageUrl);
            reportUrl();
          }
        };
        // The frame shares Studio's session history: a native push would add to Studio's own Back.
        const routes = [{ state: history.state, url: pageUrl }];
        let route = 0;
        // As in browsers, the panel's Back and Forward skip entries a page added without the user acting.
        const stepFrom = (step) => {
          let to = route + step;
          while (routes[to]?.skip && navigator.userActivation?.hasBeenActive === false) to += step;
          return to;
        };
        const tellHashChange = (from) => {
          if (new URL(from).hash !== new URL(pageUrl).hash) dispatchEvent(new HashChangeEvent("hashchange", { oldURL: from, newURL: pageUrl }));
        };
        const tellHistory = () => post({ type: "history", back: Boolean(routes[stepFrom(-1)]), forward: Boolean(routes[stepFrom(1)]) });
        const pushRoute = (state, title, next) => {
          routes[route].scroll = { x: scrollX, y: scrollY };
          routes[route].skip = navigator.userActivation?.hasBeenActive === false;
          if (!routes[route].skip) pushed = true;
          setRoute(state, title, next);
          routes.splice(++route);
          routes[route] = { state: history.state, url: pageUrl };
          tellHistory();
        };
        const moveRoute = (to) => {
          const target = routes[to], from = pageUrl;
          routes[route].scroll = { x: scrollX, y: scrollY };
          route = to;
          setRoute(target.state, "", target.url);
          dispatchEvent(new PopStateEvent("popstate", { state: history.state }));
          if (target.scroll && history.scrollRestoration !== "manual") scrollTo(target.scroll.x, target.scroll.y);
          tellHashChange(from);
          tellHistory();
        };
        for (const method of ["pushState", "replaceState"]) {
          history[method] = function (state, title, url) {
            const raw = url != null ? String(url) : null;
            let next = raw !== null ? resolve(raw) : null;
            // A router that builds its URL from location.pathname gets "srcdoc": put the page's path back.
            // Next.js cuts location.href past "about://" and gets "cdoc", which its state keeps for Back.
            const fromShell = raw !== null && (/^(?:about:(?:\/\/)?)?srcdoc(?=[?#]|$)/.exec(raw) || /^\/?cdoc(?=[?#]|$)/.exec(raw));
            if (fromShell && cfg.url) {
              const page = new URL(pageUrl);
              const path = page.pathname + raw.slice(fromShell[0].length);
              next = new URL(path, page.origin).href;
              if (state?.__N && state.as === raw) state = { ...state, as: path };
            }
            // A router re-asserting the shell's own path is not a navigation.
            if (next && new URL(next).pathname === shellPathname) next = null;
            if (method === "pushState") pushRoute(state, title, next);
            else {
              setRoute(state, title, next);
              routes[route] = { state: history.state, url: pageUrl };
            }
          };
        }
        history.go = function (delta) {
          const step = Math.trunc(Number(delta)) || 0;
          setTimeout(() => {
            if (!step) post({ type: "reload" });
            else if (!routes[route + step]) post({ type: step < 0 ? "back" : "forward" });
            else moveRoute(route + step);
          });
        };
        history.back = () => history.go(-1);
        history.forward = () => history.go(1);
        // A script's location.hash is a native step (history.length grows): the page's Back takes it too.
        let nativeLength = history.length;
        addEventListener("hashchange", (event) => {
          if (!event.isTrusted) return;
          const pushed = history.length > nativeLength;
          nativeLength = history.length;
          const next = new URL(pageUrl);
          next.hash = location.hash;
          if (next.href === pageUrl) return;
          if (pushed) pushRoute(history.state, "", next.href);
          else {
            setRoute(history.state, "", next.href);
            routes[route] = { state: history.state, url: pageUrl };
          }
        });
        // Catch navigations the click and submit handlers miss (location.href, reload).
        if (window.navigation) {
          window.navigation.addEventListener("navigate", (event) => {
            if (event.destination.sameDocument || event.hashChange || !event.cancelable) return;
            event.preventDefault();
            if (event.navigationType === "reload") post({ type: "reload" });
            else navigate(event.destination.url, false);
          });
        }
        // A blank popup the page then points somewhere (FileSaver.js sends it the file): open or save that.
        const blankPopup = () => {
          // Pointed there after the click's activation ran out, a new tab would be refused: open it here instead.
          const go = (url) => navigate(String(url), navigator.userActivation?.isActive !== false);
          const location = { set href(url) { go(url); }, assign: go, replace: go };
          return { closed: false, document: { title: "", body: {} }, get location() { return location; }, set location(url) { go(url); }, close() {}, focus() {} };
        };
        // Popup blocker: only open tabs on user activation.
        window.open = (url) => {
          const target = url == null ? "" : String(url).trim();
          if (!target || /^about:blank$/i.test(target)) return blankPopup();
          if (/^(?:blob|data):/i.test(target) || navigator.userActivation?.isActive !== false) navigate(target, true);
          return null;
        };

        const linkFrom = (event) => {
          for (const node of event.composedPath()) {
            if (node instanceof Element && node.matches("a[href], area[href]")) return node;
          }
          return null;
        };
        // Act once the page's own handlers have run: one that cancels the event (a router's link,
        // a form sent with fetch) keeps it in the page, as in a browser.
        const unlessCancelled = (event, action) => {
          let cancelled = event.defaultPrevented;
          Event.prototype.preventDefault.call(event);
          Object.defineProperties(event, {
            preventDefault: { value: () => { cancelled = true; } },
            defaultPrevented: { get: () => cancelled },
            returnValue: { get: () => !cancelled, set: (value) => { if (value === false) cancelled = true; } },
          });
          // An inline handler's "return false" cancels inside the engine: wrap them for this event.
          const slot = "on" + event.type;
          const inline = [];
          for (const node of event.composedPath()) {
            const handler = node[slot];
            if (typeof handler !== "function") continue;
            inline.push([node, handler]);
            node[slot] = function (...args) {
              const result = handler.apply(this, args);
              if (result === false) cancelled = true;
              return result;
            };
          }
          setTimeout(() => {
            for (const [node, handler] of inline) node[slot] = handler;
            if (!cancelled) action();
          });
        };
        const fileAt = (raw, name) =>
          nativeFetch(raw).then((response) => response.blob()).then((blob) => ({ name: name || "download", blob }), () => null);
        // Read at the click: a page may revoke a blob: URL as soon as its click returns.
        const fileFrom = (link, raw) =>
          link.hasAttribute("download") && /^(?:blob|data):/i.test(raw) ? fileAt(raw, link.getAttribute("download")) : null;
        const siteFile = (link, raw) => {
          if (!link.hasAttribute("download") || raw.startsWith("#")) return null;
          const url = resolve(raw);
          try { return url && /^https?:/i.test(url) && new URL(url).origin === new URL(pageUrl).origin ? url : null; } catch { return null; }
        };
        const onLinkClick = (event) => {
          const link = linkFrom(event);
          if (!link) return;
          const raw = (link.getAttribute("href") || "").trim();
          if (/^javascript:/i.test(raw)) return;
          const modified = event.button === 1 || event.metaKey || event.ctrlKey || event.shiftKey;
          if (!raw.startsWith("#")) post({ type: "linkClick", url: resolve(raw) });
          const name = link.getAttribute("download");
          let file = fileFrom(link, raw);
          unlessCancelled(event, () => {
            // The page's own click handler may have set the file; a rename keeps the bytes already read.
            const now = (link.getAttribute("href") || "").trim();
            const final = link.getAttribute("download");
            if (now !== raw || !file) {
              if (now !== raw || final !== name) file = fileFrom(link, now);
            } else if (final !== name) file = final === null ? null : file.then((got) => got && { ...got, name: final || "download" });
            if (file) {
              file.then((download) => download && post({ type: "download", ...download }));
              return;
            }
            const url = siteFile(link, now);
            if (url) {
              post({ type: "download", url, name: final || "" });
              return;
            }
            // Keep "#" links on the page; against <base> they would navigate.
            if (raw.startsWith("#")) {
              if (raw.length > 1) followHash(raw);
              return;
            }
            navigate(raw, modified || /^_blank$/i.test(link.target || ""), modified);
          });
        };
        document.addEventListener("click", onLinkClick, true);
        document.addEventListener("auxclick", (event) => { if (event.button === 1) onLinkClick(event); }, true);
        // A script's click on a download link outside the document (FileSaver.js) never reaches the listener above.
        const clickDetached = (anchor, click) => {
          if (!(anchor instanceof HTMLAnchorElement) || anchor.isConnected || !anchor.hasAttribute("download")) return click();
          anchor.addEventListener("click", onLinkClick);
          try { return click(); } finally { anchor.removeEventListener("click", onLinkClick); }
        };
        const anchorClick = HTMLAnchorElement.prototype.click;
        HTMLAnchorElement.prototype.click = function () { clickDetached(this, () => anchorClick.call(this)); };
        const dispatch = EventTarget.prototype.dispatchEvent;
        EventTarget.prototype.dispatchEvent = function (event) {
          return event?.type === "click" ? clickDetached(this, () => dispatch.call(this, event)) : dispatch.call(this, event);
        };

        const submitForm = (form, submitter) => {
          const method = ((submitter && submitter.getAttribute("formmethod")) || form.getAttribute("method") || "get").toLowerCase();
          const action = resolve((submitter && submitter.getAttribute("formaction")) || form.getAttribute("action") || pageUrl);
          if (!action || method === "dialog") return;
          const params = new URLSearchParams();
          let data;
          try { data = new FormData(form, submitter || undefined); } catch { data = new FormData(form); }
          // Files can't go through the proxy: say so rather than send the form without them.
          for (const value of data.values()) {
            if (typeof value !== "string" && (value.name || value.size)) { post({ type: "upload" }); return; }
          }
          for (const [key, value] of data) if (typeof value === "string") params.append(key, value);
          const target = (submitter && submitter.getAttribute("formtarget")) || form.target || "";
          if (method === "post") {
            post({ type: "navigate", url: action, method: "POST", body: params.toString(), newTab: /^_blank$/i.test(target) });
          } else {
            const url = new URL(action);
            url.search = params.toString();
            navigate(url.href, /^_blank$/i.test(target));
          }
        };
        // requestSubmit() stays native: it validates the form, then fires this event.
        document.addEventListener("submit", (event) => {
          const { target, submitter } = event;
          unlessCancelled(event, () => submitForm(target, submitter));
        }, true);
        HTMLFormElement.prototype.submit = function () { submitForm(this, null); };
        let scriptedEdit = 0;
        let editingKey = false;
        // execCommand produces trusted input even when a page calls it on load.
        const execCommand = Function.prototype.call.bind(Document.prototype.execCommand);
        Document.prototype.execCommand = function (...args) {
          scriptedEdit += 1;
          try { return execCommand(this, ...args); }
          finally { scriptedEdit -= 1; }
        };
        document.addEventListener("keydown", (event) => {
          const target = event.composedPath()[0];
          if (!event.isTrusted || !(target instanceof Element) || !(target.matches("input, textarea") || target.isContentEditable)) return;
          if (event.key.length !== 1 && !["Backspace", "Delete", "Enter"].includes(event.key)) return;
          editingKey = true;
          setTimeout(() => { editingKey = false; });
        }, true);
        for (const type of ["input", "paste", "cut"]) document.addEventListener(type, (event) => {
          if (event.isTrusted && (!scriptedEdit || editingKey)) edited(true);
        }, true);

        const report = () => {
          const icon = document.querySelector("link[rel~='icon'][href], link[rel='shortcut icon'][href], link[rel='apple-touch-icon'][href]");
          post({
            type: "loaded",
            title: document.title || "",
            favicon: icon ? resolve(icon.getAttribute("href")) : resolve("/favicon.ico"),
          });
          tellHistory();
          if (cfg.scroll && history.scrollRestoration !== "manual") {
            const restore = () => scrollTo(cfg.scroll.x, cfg.scroll.y);
            restore();
            // Again after images load and grow the page, unless the reader has scrolled.
            const settled = scrollY;
            addEventListener("load", () => { if (scrollY === settled) restore(); }, { once: true });
          } else if (new URL(pageUrl).hash) scrollToHash(new URL(pageUrl).hash);
        };
        if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", report, { once: true });
        else report();
        // Watch <head> only; the whole document fires on every DOM change.
        let lastTitle = null;
        const titleObserver = new MutationObserver(() => {
          const title = document.title || "";
          if (title === lastTitle) return;
          lastTitle = title;
          // Address first, or the title goes to the page before.
          sendUrl();
          post({ type: "title", title });
        });
        const observeTitle = () => {
          if (document.head) titleObserver.observe(document.head, { childList: true, characterData: true, subtree: true });
        };
        if (document.head) observeTitle();
        else document.addEventListener("DOMContentLoaded", observeTitle, { once: true });
        if (cfg.refresh) {
          setTimeout(() => post({ type: "navigate", url: cfg.refresh.url, replace: true }), cfg.refresh.delay * 1000);
        }
        window.addEventListener("keydown", (event) => {
          if ((event.metaKey || event.ctrlKey) && ["l", "t", "w", "r", "f", "d"].includes(event.key.toLowerCase())) {
            event.preventDefault();
            post({ type: "shortcut", key: event.key.toLowerCase(), shift: event.shiftKey });
          }
        }, true);
        // Zoom keys and Ctrl+wheel (a pinch, too) zoom this page through the panel, not the app
        // around it: Cmd on macOS, Ctrl elsewhere, as the app's own zoom keys.
        const mac = /Mac|iPhone|iPad/.test(navigator.platform);
        window.addEventListener("keydown", (event) => {
          if (event.isComposing || event.altKey || !(mac ? event.metaKey && !event.ctrlKey : event.ctrlKey && !event.metaKey)) return;
          const key = event.key;
          const code = event.code;
          const direction = key === "+" || key === "=" || code === "NumpadAdd" || code === "Equal" ? 1
            : key === "-" || key === "_" || code === "NumpadSubtract" || code === "Minus" ? -1
            : key === "0" || code === "Digit0" || code === "Numpad0" ? 0 : null;
          if (direction === null) return;
          event.preventDefault();
          post({ type: "zoom", direction, wheel: false });
        }, true);
        let wheelTravel = 0;
        let wheelAt = 0;
        window.addEventListener("wheel", (event) => {
          if (!event.ctrlKey || event.metaKey || event.altKey || event.deltaY === 0) return;
          event.preventDefault();
          const delta = event.deltaY * (event.deltaMode === 1 ? 40 : event.deltaMode === 2 ? 800 : 1);
          if (event.timeStamp - wheelAt > 250 || Math.sign(delta) !== Math.sign(wheelTravel)) wheelTravel = 0;
          wheelAt = event.timeStamp;
          wheelTravel += delta;
          if (Math.abs(wheelTravel) < 50) return;
          post({ type: "zoom", direction: wheelTravel < 0 ? 1 : -1, wheel: true });
          wheelTravel = 0;
        }, { passive: false, capture: true });
        const applyZoom = (zoom) => {
          const value = Number(zoom);
          if (!(value >= 0.25 && value <= 5)) return;
          document.documentElement.style.zoom = value === 1 ? "" : String(value);
        };
        if (cfg.zoom) {
          if (document.documentElement) applyZoom(cfg.zoom);
          document.addEventListener("DOMContentLoaded", () => applyZoom(cfg.zoom), { once: true });
        }
        // Mute tab: media elements (in the page or not, as new Audio() makes) play muted, and
        // Web Audio is suspended. Set before the page's scripts run, so it sees every element.
        const setMuted = (() => {
          let muted = false;
          const silenced = new Set();
          const contexts = new Set();
          // Contexts this suspended, so unmuting resumes only those and not one the page paused.
          const paused = new Set();
          const pause = (context) => {
            if (context.state !== "running") return;
            paused.add(context);
            context.suspend().catch(() => {});
          };
          const silence = (media) => {
            if (!muted || media.muted) return;
            media.muted = true;
            silenced.add(media);
          };
          const play = HTMLMediaElement.prototype.play;
          HTMLMediaElement.prototype.play = function (...args) {
            silence(this);
            return play.apply(this, args);
          };
          document.addEventListener("play", (event) => event.target instanceof HTMLMediaElement && silence(event.target), true);
          // A page unmuting its own player while the tab is muted is muted again.
          document.addEventListener("volumechange", (event) => event.target instanceof HTMLMediaElement && silence(event.target), true);
          for (const name of ["AudioContext", "webkitAudioContext"]) {
            const Base = window[name];
            if (typeof Base !== "function") continue;
            window[name] = class extends Base {
              constructor(...args) {
                super(...args);
                contexts.add(this);
                if (muted) pause(this);
              }
              resume() {
                if (!muted) return super.resume();
                // Held until the tab is unmuted, which resumes it then.
                paused.add(this);
                return Promise.resolve();
              }
            };
          }
          return (value) => {
            muted = value === true;
            if (muted) {
              for (const media of document.querySelectorAll("audio, video")) silence(media);
              for (const context of contexts) pause(context);
              return;
            }
            for (const media of silenced) media.muted = false;
            silenced.clear();
            for (const context of paused) context.resume().catch(() => {});
            paused.clear();
          };
        })();
        if (cfg.muted) setMuted(true);
        // Annotate: the panel marks parts of the page to ask about (_ANNOTATE_JS). Its code comes from
        // the panel when annotate mode turns on, so pages never annotated don't parse it. Until then
        // only the latest on/off and numbering are kept, to apply once it is installed.
        let annotation = null, wanted = null, numbers = null, agent = null;
        const install = (code) => {
          if (annotation || typeof code !== "string" || code.length > 262144) return;
          try { annotation = compile("post", code)(post); } catch { return; }
          if (wanted?.on) annotation.start(wanted.color);
          if (numbers) annotation.number(numbers);
          wanted = numbers = null;
        };
        // The page as it is now, for printing: scripts' DOM, typed values and canvases included.
        // Printed from a copy in a separate frame, as this sandbox can't open the print dialog.
        const snapshot = () => {
          try {
            const source = document.documentElement;
            const copy = source.cloneNode(true);
            const twins = (selector) => [source.querySelectorAll(selector), copy.querySelectorAll(selector)];
            const [fields, fieldCopies] = twins("input, textarea, select");
            fields.forEach((field, index) => {
              const twin = fieldCopies[index];
              if (!twin) return;
              if (field.tagName === "TEXTAREA") twin.textContent = field.value;
              else if (field.tagName === "SELECT") [...twin.options].forEach((option, at) => option.toggleAttribute("selected", Boolean(field.options[at]?.selected)));
              else if (field.type === "checkbox" || field.type === "radio") twin.toggleAttribute("checked", field.checked);
              else if (field.type !== "password" && field.type !== "file") twin.setAttribute("value", field.value);
            });
            const [canvases, canvasCopies] = twins("canvas");
            canvases.forEach((canvas, index) => {
              const twin = canvasCopies[index];
              if (!twin) return;
              try {
                const image = document.createElement("img");
                for (const name of ["class", "style", "width", "height"]) if (twin.hasAttribute(name)) image.setAttribute(name, twin.getAttribute(name));
                image.src = canvas.toDataURL();
                twin.replaceWith(image);
              } catch {}
            });
            // Styles added through the CSSOM (CSS-in-JS) aren't in the markup.
            const [styles, styleCopies] = twins("style");
            styles.forEach((style, index) => {
              try {
                const rules = style.sheet ? [...style.sheet.cssRules].map((rule) => rule.cssText).join("\n") : null;
                if (rules && styleCopies[index]) styleCopies[index].textContent = rules;
              } catch {}
            });
            try {
              const adopted = (document.adoptedStyleSheets || []).flatMap((sheet) => [...sheet.cssRules].map((rule) => rule.cssText));
              if (adopted.length) {
                const extra = document.createElement("style");
                extra.textContent = adopted.join("\n");
                (copy.querySelector("head") || copy).appendChild(extra);
              }
            } catch {}
            for (const node of copy.querySelectorAll("script, [data-unsloth-annotate]")) node.remove();
            const html = "<!doctype html>" + copy.outerHTML;
            return html.length <= 8 * 1024 * 1024 ? html : null;
          } catch {
            return null;
          }
        };

        // Find in page for Unsloth's find bar: every visible match of the query, case-insensitive,
        // painted with the same two highlights as the chat's (all matches, then the active one) and
        // counted back to the bar. Highlights sit over the text, so the page itself is not changed.
        const finder = (() => {
          const MAX = 1000;
          const SKIP = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "TEMPLATE", "SELECT", "OPTION", "TEXTAREA"]);
          const painted = typeof Highlight === "function" && typeof CSS !== "undefined" && CSS.highlights;
          let ranges = [];
          let active = -1;
          let styled = false;
          const style = () => {
            if (styled || !painted) return;
            styled = true;
            const sheet = document.createElement("style");
            sheet.textContent = "::highlight(unsloth-find){background-color:#ffd84d;color:#1a1a1a}::highlight(unsloth-find-active){background-color:#ff8c1a;color:#1a1a1a}";
            (document.head || document.documentElement).appendChild(sheet);
          };
          const shown = (element) => {
            if (typeof element.checkVisibility === "function") return element.checkVisibility({ visibilityProperty: true });
            return element.getClientRects().length > 0;
          };
          const collect = (query) => {
            const needle = query.toLowerCase();
            const found = [];
            if (!document.body) return found;
            const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, {
              acceptNode: (node) => {
                const element = node.parentElement;
                if (!element || SKIP.has(element.tagName) || element.closest("[data-unsloth-annotate]")) return NodeFilter.FILTER_REJECT;
                return NodeFilter.FILTER_ACCEPT;
              },
            });
            for (let node = walker.nextNode(); node && found.length < MAX; node = walker.nextNode()) {
              const text = node.nodeValue || "";
              const lower = text.toLowerCase();
              // Lowercasing can change a few characters' lengths; those nodes would map wrongly.
              if (lower.length !== text.length) continue;
              let at = lower.indexOf(needle);
              if (at < 0 || !shown(node.parentElement)) continue;
              while (at >= 0 && found.length < MAX) {
                const range = document.createRange();
                range.setStart(node, at);
                range.setEnd(node, at + needle.length);
                found.push(range);
                at = lower.indexOf(needle, at + needle.length);
              }
            }
            return found;
          };
          const paint = () => {
            if (!painted) return;
            style();
            if (ranges.length) CSS.highlights.set("unsloth-find", new Highlight(...ranges));
            else CSS.highlights.delete("unsloth-find");
            if (ranges[active]) CSS.highlights.set("unsloth-find-active", new Highlight(ranges[active]));
            else CSS.highlights.delete("unsloth-find-active");
          };
          const reveal = () => {
            const range = ranges[active];
            if (!range) return;
            const rect = range.getBoundingClientRect();
            if (rect.top < 48 || rect.bottom > innerHeight - 24 || rect.left < 0 || rect.right > innerWidth) {
              range.startContainer.parentElement?.scrollIntoView({ block: "center", inline: "nearest" });
            }
            // Without highlights, the selection marks the match instead.
            if (!painted) {
              const selection = getSelection();
              selection?.removeAllRanges();
              selection?.addRange(range);
            }
          };
          const report = () => post({ type: "findResult", count: ranges.length, active });
          return {
            search: (query) => {
              ranges = query ? collect(query) : [];
              // From where the reader is: the first match at or below the top of the view.
              const below = ranges.findIndex((range) => range.getBoundingClientRect().bottom >= 0);
              active = ranges.length ? Math.max(below, 0) : -1;
              paint();
              reveal();
              report();
            },
            step: (delta) => {
              if (ranges.length) {
                active = (active + delta + ranges.length) % ranges.length;
                paint();
                reveal();
              }
              report();
            },
          };
        })();
        // Commands from the panel, relayed by the shell (the only parent this page has).
        window.addEventListener("message", (event) => {
          if (event.source !== parent) return;
          const data = event.data;
          if (!data || data.type !== "unsloth:browser-command") return;
          if (data.command === "annotateInstall") install(data.code);
          else if (data.command === "annotate") {
            if (!annotation) wanted = { on: data.on === true, color: data.color };
            else if (data.on === true) annotation.start(data.color);
            else annotation.stop();
          }
          else if (data.command === "annotateForget") annotation?.forget(Number(data.id));
          else if (data.command === "annotateNumbers") annotation ? annotation.number(data.numbers) : (numbers = data.numbers);
          else if (data.command === "zoom") {
            applyZoom(data.value);
            // A zoom fires no scroll or resize, so marks are redrawn here.
            annotation?.redraw();
          }
          else if (data.command === "mute") setMuted(data.on === true);
          else if (data.command === "find" && typeof data.query === "string" && data.query.length <= 1000) finder.search(data.query);
          else if (data.command === "findStep") finder.step(data.delta === -1 ? -1 : 1);
          else if (data.command === "snapshot") post({ type: "snapshot", html: snapshot() });
          else if (data.command === "go") {
            const to = stepFrom(data.delta === -1 ? -1 : 1);
            if (routes[to]) moveRoute(to);
            else post({ type: to < route ? "back" : "forward" });
          }
          else if (data.command === "agent" && typeof data.id === "string") {
            // Browser use: the panel's agent code (agent/page-agent.ts), installed on first use.
            if (!agent && typeof data.code === "string" && data.code.length <= 262144) {
              // Its own return value, not window's key: a page script can set that key first.
              try { agent = compile("return " + data.code)() || null; } catch {}
            }
            post({ type: "agent", id: data.id, installed: Boolean(agent), result: agent ? agent.run(data.op || {}) : null });
          }
        });
        // The panel may have asked for annotate before this page could hear it.
        post({ type: "annotate", event: "ready" });
      };
      const escapeAttr = (value) => value.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
      const inject = (html, tags) => {
        // Bootstrap before even malformed pages' scripts, preserving their document mode.
        const doctype = /^(?:\s|<!--[\s\S]*?-->)*<!doctype[^>]*>/i.exec(html)?.[0] || "";
        return doctype + "<html><head>" + tags + "</head>" + html.slice(doctype.length);
      };
      const FOLLOW_CLICK_MS = 3000;
      const sameOrigin = (a, b) => { try { return new URL(a).origin === new URL(b).origin; } catch { return false; } };
      let page = null;
      let inputPort = null;
      let lastInput = -Infinity;
      let clicked = null;
      window.addEventListener("message", (event) => {
        // Relay the page's messages; the panel only trusts this window.
        if (page && event.source === page.contentWindow) {
          if (event.data?.source === "unsloth-browser-input" && !inputPort && event.ports.length === 1) {
            inputPort = event.ports[0];
            inputPort.onmessage = ({ data }) => {
              if (typeof data !== "boolean") return;
              const now = performance.now();
              if (data && now - lastInput < 1000) return;
              lastInput = data ? now : -Infinity;
              parent.postMessage({ source: "unsloth-browser", type: "typed", reset: !data }, "*");
            };
          }
          if (!event.data || event.data.source !== "unsloth-browser" || event.data.type === "typed") return;
          if (event.data.type === "linkClick") clicked = { url: event.data.url, at: Date.now() };
          else parent.postMessage(event.data, "*");
          return;
        }
        if (event.source !== parent) return;
        const data = event.data;
        if (page) {
          if (data && data.type === "unsloth:browser-command") page.contentWindow.postMessage(data, "*");
          return;
        }
        // Only the parent may drive the shell, once.
        if (!data || data.type !== "unsloth:browser-html" || typeof data.html !== "string") return;
        const cfg = { url: data.url || null, ownBase: data.ownBase === true, anyOrigin: data.anyOrigin === true, siteCookies: data.siteCookies === true, cookieWrites: 0, refresh: data.refresh || null, zoom: Number(data.zoom) || 1, muted: data.muted === true, storage: data.storage || null, scroll: data.scroll || null, block: data.block || null };
        const base = data.base ? `<base href="${escapeAttr(data.base)}">` : "";
        const script = `<script>{ const cfg = ${JSON.stringify(cfg).replace(/</g, "\\u003c")}; (${boot.toString()})(cfg, (${blocker.toString()})(cfg)); }<\/script>`;
        page = document.createElement("iframe");
        page.setAttribute("sandbox", "allow-scripts allow-forms");
        page.setAttribute("allow", "clipboard-write");
        page.setAttribute("allowfullscreen", "");
        const blocking = blocker(cfg);
        page.srcdoc = inject(blocking ? blocking.clean(data.html) : data.html, base + script);
        document.body.appendChild(page);
        // A script navigation the page's hooks missed (no Navigation API) hits the lock below; the
        // report only names the origin, so the panel can say what happened but not follow it.
        let blocked = false;
        document.addEventListener("securitypolicyviolation", (event) => {
          if (event.effectiveDirective !== "frame-src") return;
          // Next.js loads its own links in full here, as it sees them as another origin: follow the click.
          if (clicked && Date.now() - clicked.at < FOLLOW_CLICK_MS && sameOrigin(clicked.url, event.blockedURI)) {
            parent.postMessage({ source: "unsloth-browser", type: "navigate", url: clicked.url }, "*");
            clicked = null;
            return;
          }
          if (blocked) return;
          blocked = true;
          parent.postMessage({ source: "unsloth-browser", type: "scriptNavigation" }, "*");
        });
        const lock = document.createElement("meta");
        lock.httpEquiv = "Content-Security-Policy";
        lock.content = "frame-src 'none'";
        document.head.appendChild(lock);
      });
    </script>
  </body>
</html>"""

_FRAME_HTML = _FRAME_HTML.replace("/* BROWSER_BLOCKING_JS */", BROWSER_BLOCKING_JS.strip(), 1)
_FRAME_HTML = _FRAME_HTML.replace(
    "/* BROWSER_BLOCKED_ELEMENTS_JS */", BROWSER_BLOCKED_ELEMENTS_JS.strip(), 1
)
_FRAME_HTML = _FRAME_HTML.replace("/* BROWSER_NETWORK_JS */", BROWSER_NETWORK_JS.strip(), 1)
_FRAME_HTML = _FRAME_HTML.replace("/* PAGE_STORAGE_JS */", _PAGE_STORAGE_JS.strip(), 1)

_ANNOTATE_JS = r"""
          // Clicks mark these whole; anything else marks the nearest element that holds text itself.
          const BLOCK = "p, li, h1, h2, h3, h4, h5, h6, pre, blockquote, td, th, dt, dd, figcaption, caption, img, picture, video, svg, button, label, a[href], input, textarea, select";
          // A list item marks its own line, not the lists nested under it.
          const NESTED = "ul, ol, table, pre, blockquote, div";
          const MEDIA = /^(img|picture|video|svg)$/i;
          const PAD = 5, DRAG = 4, MAX_QUOTE = 4000, PIN = 28;
          // An element covering most of the view is a layout box, not something to ask about.
          const MAX_SHARE = 0.6;
          const MAX_PARTS = 50, MAX_KEY = 120, RETRY_MS = 500, MAX_RETRIES = 20;
          const FIELD = /^(input|textarea|select)$/i;
          const marks = new Map(), gone = new Map();
          let retry = 0, retries = 0;
          let on = false, press = null, hover = null, nextId = 1, color = "#3b82f6";
          let frame = 0, pending = null, lastMove = null, overlay = null;
          const send = (event, data) => post({ type: "annotate", event, ...data });
          const hasOwnText = (element) =>
            [...element.childNodes].some((node) => node.nodeType === Node.TEXT_NODE && node.textContent.trim());
          const tooBig = (element) => {
            const rect = element.getBoundingClientRect();
            return rect.width * rect.height > innerWidth * innerHeight * MAX_SHARE;
          };
          const rangeOf = (element) => {
            const range = document.createRange();
            if (MEDIA.test(element.tagName) || FIELD.test(element.tagName) || !element.textContent.trim()) {
              range.selectNode(element);
              return range;
            }
            range.selectNodeContents(element);
            if (element.tagName === "LI") {
              const nested = [...element.children].find((child) => child.matches(NESTED));
              if (nested) range.setEndBefore(nested);
            }
            return range;
          };
          const blockAt = (target) => {
            if (!(target instanceof Element) || target === overlay) return null;
            let element = target.closest(BLOCK);
            if (!element) {
              element = target;
              while (element && element !== document.body && !hasOwnText(element)) element = element.parentElement;
            }
            if (!element || element === document.body || element === document.documentElement || tooBig(element)) return null;
            return [element];
          };
          const overlaps = (a, b) =>
            a.width > 0 && a.height > 0 && a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
          // Everything a dragged area touches, block by block, leaving out blocks around other hits.
          const blocksIn = (area) => {
            // The blocks, and the plain elements a page puts its text in directly (a snippet's div).
            const found = [...document.body.querySelectorAll("*")]
              .filter((element) => element !== overlay && (element.matches(BLOCK) || hasOwnText(element)))
              .filter((element) => overlaps(element.getBoundingClientRect(), area) && !tooBig(element))
              .map((element) => ({ element, range: rangeOf(element) }))
              .filter(({ range }) => [...range.getClientRects()].some((rect) => overlaps(rect, area)));
            // The outermost hit wins, so a snippet keeps its bold words; but an element mostly
            // outside the area gives way to the hits inside it.
            const mostlyInside = (element) => {
              const rect = element.getBoundingClientRect();
              const width = Math.max(0, Math.min(rect.right, area.right) - Math.max(rect.left, area.left));
              const height = Math.max(0, Math.min(rect.bottom, area.bottom) - Math.max(rect.top, area.top));
              return width * height >= rect.width * rect.height * 0.5;
            };
            const kept = found.filter(({ element }) =>
              mostlyInside(element) || !found.some((other) => other.element !== element && element.contains(other.element)));
            const hits = kept.filter(({ element }) => !kept.some((other) => other.element !== element && other.element.contains(element)));
            return hits.map(({ element }) => element);
          };
          // What a blank area is pinned to: a bar fixed on screen it sits on, else the content of
          // whatever scrolls under it, so the area keeps to its place on the page as it scrolls.
          const anchorOf = (area) => {
            const at = document.elementFromPoint(area.left + area.width / 2, area.top + area.height / 2);
            let element = at instanceof Element ? at : null;
            for (; element && element !== document.body && element !== document.documentElement; element = element.parentElement) {
              const style = getComputedStyle(element);
              // A layer over the whole view is no bar; the page scrolls under it.
              if (style.position === "fixed") return tooBig(element) ? document.documentElement : element;
              const scrolls = /auto|scroll/.test(style.overflowX + style.overflowY) &&
                (element.scrollHeight > element.clientHeight || element.scrollWidth > element.clientWidth);
              if (scrolls) return element.firstElementChild || element;
            }
            return document.documentElement;
          };
          const partOf = (element) => {
            const path = [];
            for (let node = element; node.parentElement; node = node.parentElement) path.unshift([...node.parentElement.children].indexOf(node));
            return { path, tag: element.tagName.toLowerCase(), text: keyOf(element) };
          };
          const keyOf = (element) => {
            if (MEDIA.test(element.tagName)) return (element.getAttribute("alt") || element.getAttribute("aria-label") || "").slice(0, MAX_KEY);
            return element === document.documentElement ? "" : textOf([element]).slice(0, MAX_KEY);
          };
          const findPart = ({ path, tag, text }) => {
            const matches = (element) => element?.tagName.toLowerCase() === tag && (!text || keyOf(element) === text);
            let element = document.documentElement;
            for (const step of path) element = element?.children[step];
            if (matches(element)) return element;
            let found = null;
            if (text) for (const candidate of [...document.getElementsByTagName(tag)].slice(0, 5000)) {
              if (!matches(candidate)) continue;
              if (found) return null;
              found = candidate;
            }
            return found;
          };
          const elementsOf = (mark) => {
            if (mark.elements?.every((element) => element.isConnected)) return mark.elements;
            mark.unfound = true;
            if (performance.now() - (mark.soughtAt ?? -RETRY_MS) < RETRY_MS / 2) return null;
            mark.soughtAt = performance.now();
            const found = mark.saved.parts.map(findPart).filter(Boolean);
            mark.elements = found.length * 2 >= mark.saved.parts.length ? found : null;
            mark.unfound = !mark.elements;
            return mark.elements;
          };
          // Where a mark is now: a drag as drawn, a click around its target, a blank area by its anchor.
          const markBox = (mark) => {
            const elements = elementsOf(mark);
            if (!elements) return null;
            const { area, drag } = mark.saved;
            const rect = area ? elements[0].getBoundingClientRect() : boxOf(elements.map(rangeOf));
            if (!rect || !drag) return rect;
            const k = zoomOf() / drag.zoom, pad = area ? 0 : PAD;
            return { left: rect.left + pad + drag.dx * k, top: rect.top + pad + drag.dy * k, width: drag.width * k, height: drag.height * k };
          };
          const boxOf = (ranges) => {
            let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity;
            for (const range of ranges) {
              for (const rect of range.getClientRects()) {
                if (!rect.width && !rect.height) continue;
                left = Math.min(left, rect.left); top = Math.min(top, rect.top);
                right = Math.max(right, rect.right); bottom = Math.max(bottom, rect.bottom);
              }
            }
            if (!Number.isFinite(left)) return null;
            return { left: left - PAD, top: top - PAD, width: right - left + PAD * 2, height: bottom - top + PAD * 2 };
          };
          const fieldName = (field) =>
            (/^(button|submit|reset)$/i.test(field.type) && field.value) || field.getAttribute("aria-label") || field.labels?.[0]?.textContent ||
            field.getAttribute("placeholder") || field.getAttribute("title") || field.getAttribute("name") || field.type || "";
          const textOf = (elements) =>
            elements.map((element) => {
              if (FIELD.test(element.tagName)) return fieldName(element);
              const range = rangeOf(element);
              if (!element.querySelector("textarea, script, style, noscript")) return range.toString();
              const copy = range.cloneContents();
              for (const node of copy.querySelectorAll("textarea, script, style, noscript")) node.remove();
              return copy.textContent;
            }).join(" ").replace(/\s+/g, " ").trim();
          const WORD = /[\u3001-\u9fff\uac00-\ud7af\uff00-\uffef]|[^\s\u3001-\u9fff\uac00-\ud7af\uff00-\uffef]+/g;
          const UNREAD = "textarea, input, select, script, style, noscript";
          const wordsIn = (elements, area) => {
            if (elements.some((element) => element.matches(UNREAD) || element.querySelector(UNREAD))) return null;
            const centred = (rect) => {
              const middle = rect.top + rect.height / 2;
              return overlaps(rect, area) && middle >= area.top && middle <= area.bottom;
            };
            let first = null, last = null;
            for (const element of elements) {
              const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
              for (let node = walker.nextNode(); node; node = walker.nextNode()) {
                for (const { index, 0: word } of node.data.matchAll(WORD)) {
                  const at = document.createRange();
                  at.setStart(node, index);
                  at.setEnd(node, index + word.length);
                  if (![...at.getClientRects()].some(centred)) continue;
                  first ||= { element, at };
                  last = { element, at };
                }
              }
            }
            if (!first) return null;
            const from = elements.indexOf(first.element), to = elements.indexOf(last.element);
            return elements.slice(from, to + 1).map((element) => {
              const range = rangeOf(element);
              if (element === first.element) range.setStart(first.at.startContainer, first.at.startOffset);
              if (element === last.element) range.setEnd(last.at.endContainer, last.at.endOffset);
              return range.toString();
            }).join(" ").replace(/\s+/g, " ").trim();
          };
          const quoteOf = (elements, area) => {
            const text = (area && wordsIn(elements, area)) || textOf(elements);
            return text.length > MAX_QUOTE ? text.slice(0, MAX_QUOTE - 1) + "…" : text;
          };
          const elementOf = (elements) => {
            let element = elements[0];
            while (!elements.every((other) => element.contains(other)) && element.parentElement) element = element.parentElement;
            const plain = /^[A-Za-z][\w-]{0,30}$/;
            const steps = [];
            for (let node = element; node && steps.length < 4; node = node.parentElement) {
              const tag = node.tagName.toLowerCase(), id = node.getAttribute("id") || "";
              if (plain.test(id)) { steps.unshift(`${tag}#${id}`); break; }
              const names = [...node.classList].filter((name) => plain.test(name)).slice(0, 2);
              const twins = [...(node.parentElement?.children || [])].filter((other) => other.tagName === node.tagName);
              steps.unshift([tag, ...names].join(".") + (twins.length > 1 ? `:nth-of-type(${twins.indexOf(node) + 1})` : ""));
            }
            while (steps.length > 1 && steps.join(" > ").length > 160) steps.shift();
            return { tag: element.tagName.toLowerCase(), selector: steps.join(" > ") };
          };
          // The first picture marked, by its alt text; null when none is.
          const pictureOf = (elements) => {
            for (const element of elements) {
              const picture = MEDIA.test(element.tagName) ? element : element.querySelector("img, picture, video, svg");
              if (picture) return (picture.getAttribute("alt") || picture.getAttribute("aria-label") || "").slice(0, 300);
            }
            return null;
          };
          const same = (a, b) => a === b || (a && b && a.length === b.length && a.every((element, index) => element === b[index]));

          // Drawn here rather than in the panel, so outlines follow the pointer and the page with no
          // round trip. A closed shadow root keeps the page's styles off them.
          let root = null, outline = null, area = null;
          const zoomOf = () => parseFloat(document.documentElement.style.zoom) || 1;
          const place = (element, box, display = "block") => {
            if (!box) { element.style.display = "none"; return; }
            Object.assign(element.style, {
              display, left: box.left + "px", top: box.top + "px", width: box.width + "px", height: box.height + "px",
            });
          };
          // Constructed sheets keep the annotation UI visible under a page's style CSP.
          const addStyle = (target, css) => {
            if ("adoptedStyleSheets" in target) {
              const sheet = new CSSStyleSheet();
              sheet.replaceSync(css);
              target.adoptedStyleSheets = [...target.adoptedStyleSheets, sheet];
              return () => { target.adoptedStyleSheets = target.adoptedStyleSheets.filter((item) => item !== sheet); };
            }
            const style = document.createElement("style");
            style.textContent = css;
            (target.head || target.documentElement || target).appendChild(style);
            return () => style.remove();
          };
          const build = () => {
            overlay = document.createElement("unsloth-annotate");
            overlay.style.cssText = "all: initial; position: fixed; inset: 0; pointer-events: none; z-index: 2147483647;";
            root = overlay.attachShadow({ mode: "closed" });
            for (const name of ["hover", "area"]) {
              const element = document.createElement("div");
              element.className = name;
              root.appendChild(element);
            }
            addStyle(root, `
              :host { --c: ${color}; }
              div { position: fixed; box-sizing: border-box; border-radius: 6px; display: none; }
              .hover { border: 1.5px solid color-mix(in srgb, var(--c) 75%, transparent); transition: left .08s, top .08s, width .08s, height .08s; }
              .area, .mark { border: 1.5px dashed color-mix(in srgb, var(--c) 70%, transparent); background: color-mix(in srgb, var(--c) 6%, transparent); }
              .pin { width: ${PIN}px; height: ${PIN}px; border-radius: 50% 50% 50% 4px; background: var(--c); box-shadow: 0 0 0 2px #fff, 0 1px 4px rgb(0 0 0 / .3);
                align-items: center; justify-content: center; color: #fff; font: 600 12px/1 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-variant-numeric: tabular-nums; }
            `);
            outline = root.querySelector(".hover");
            area = root.querySelector(".area");
          };
          const pinBox = (box) => ({ left: box.left + box.width - 14, top: box.top - 18, width: PIN, height: PIN });
          const draw = () => {
            frame = 0;
            if (!on) return;
            const zoom = zoomOf();
            overlay.style.zoom = zoom === 1 ? "" : String(1 / zoom);
            place(outline, hover ? boxOf(hover.map(rangeOf)) : null);
            const rects = [];
            let unfound = false;
            for (const [id, mark] of marks) {
              mark.unfound = false;
              const box = markBox(mark);
              if (mark.unfound) unfound = true;
              place(mark.box, box);
              place(mark.pin, box && pinBox(box), "flex");
              mark.at = box;
              if (box) mark.seen = true;
              rects.push(box || mark.seen ? [id, box] : [id, box, true]);
            }
            send("rects", { rects });
            if (!unfound) retries = 0;
            else if (!retry && retries < MAX_RETRIES) retry = setTimeout(() => { retry = 0; retries++; redraw(); }, RETRY_MS);
          };
          const redraw = () => { if (on && !frame) frame = requestAnimationFrame(draw); };
          const setHover = (next) => {
            if (same(next, hover)) return;
            hover = next;
            place(outline, next ? boxOf(next.map(rangeOf)) : null);
          };
          const attach = (mark) => {
            if (!on || mark.box) return;
            mark.box = document.createElement("div");
            mark.box.className = "mark";
            mark.pin = document.createElement("div");
            mark.pin.className = "pin";
            mark.pin.textContent = mark.label || "";
            root.append(mark.box, mark.pin);
          };
          const detach = (mark) => {
            mark.box?.remove();
            mark.pin?.remove();
            mark.box = mark.pin = mark.at = null;
          };
          const createMark = (elements, saved, details) => {
            const id = nextId++;
            const mark = { elements, saved, seen: true };
            attach(mark);
            mark.at = markBox(mark);
            place(mark.box, mark.at);
            place(mark.pin, mark.at && pinBox(mark.at), "flex");
            marks.set(id, mark);
            send("mark", { id, rect: mark.at, element: elementOf(elements), anchor: saved, ...details });
          };
          const addMark = (elements, area = null) => {
            if (!elements || !elements.length) return;
            const quote = quoteOf(elements, area && new DOMRect(area.left, area.top, area.width, area.height));
            const picture = pictureOf(elements);
            if (!quote && picture === null) return;
            const kept = elements.slice(0, MAX_PARTS);
            const saved = { parts: kept.map(partOf) };
            // Keep a drag's box as drawn, not shrunk to its text.
            const content = area && boxOf(kept.map(rangeOf));
            if (content) saved.drag = { dx: area.left - content.left - PAD, dy: area.top - content.top - PAD, width: area.width, height: area.height, zoom: zoomOf() };
            createMark(kept, saved, { quote, image: picture !== null, alt: picture || "", area: false });
          };
          // An area with nothing in it marks that part of the page itself.
          const addArea = (area) => {
            const element = anchorOf(area);
            const rect = element.getBoundingClientRect();
            const drag = { dx: area.left - rect.left, dy: area.top - rect.top, width: area.width, height: area.height, zoom: zoomOf() };
            const share = (part, whole) => Math.round(Math.min(100, Math.max(0, (part / whole) * 100)) * 10) / 10;
            const box = { left: share(drag.dx, rect.width), top: share(drag.dy, rect.height), width: share(drag.width, rect.width), height: share(drag.height, rect.height) };
            createMark([element], { parts: [{ ...partOf(element), text: "" }], area: true, drag }, { quote: "", image: false, alt: "", area: true, box });
          };
          const number = (numbers) => {
            if (!Array.isArray(numbers)) return;
            for (const entry of numbers) {
              if (!Array.isArray(entry)) continue;
              const id = Number(entry[0]), value = Number(entry[1]);
              if (!Number.isSafeInteger(id) || !Number.isInteger(value) || value % 1000 < 1 || value > 1999) continue;
              let mark = marks.get(id);
              if (!mark) {
                mark = gone.get(id) || (entry[2]?.parts?.length ? { saved: entry[2], elements: null } : null);
                if (!mark) continue;
                gone.delete(id);
                marks.set(id, mark);
                nextId = Math.max(nextId, id + 1);
                attach(mark);
              }
              mark.label = String(value % 1000);
              if (mark.pin) mark.pin.textContent = mark.label;
              if (value > 1000) reveal(mark);
            }
            retries = 0;
            redraw();
          };
          const reveal = (mark) => {
            const box = markBox(mark);
            if (!box || (box.top >= 0 && box.top + box.height <= innerHeight)) return;
            if (mark.saved.area) scrollBy({ top: box.top - innerHeight / 3 });
            else mark.elements[0].scrollIntoView({ block: "center" });
          };
          const forget = (id) => {
            const mark = marks.get(id);
            if (!mark) return;
            detach(mark);
            marks.delete(id);
            gone.set(id, mark);
          };
          // A press on a mark's pin reopens its comment.
          const pinAt = (x, y) => {
            for (const [id, mark] of marks) {
              const pin = mark.at && pinBox(mark.at);
              if (pin && x >= pin.left && x <= pin.left + pin.width && y >= pin.top && y <= pin.top + pin.height) return id;
            }
            return null;
          };
          const areaFrom = (event) => ({
            left: Math.min(press.x, event.clientX), top: Math.min(press.y, event.clientY),
            width: Math.abs(event.clientX - press.x), height: Math.abs(event.clientY - press.y),
          });
          const swallow = (event) => { event.preventDefault(); event.stopPropagation(); };
          const handleMove = (event) => {
            if (press) {
              if (!press.dragging && Math.hypot(event.clientX - press.x, event.clientY - press.y) < DRAG) return;
              press.dragging = true;
              setHover(null);
              place(area, areaFrom(event));
              return;
            }
            setHover(pinAt(event.clientX, event.clientY) === null ? blockAt(event.target) : null);
          };
          const onMove = (event) => {
            event.stopPropagation();
            lastMove = event;
            if (pending) return;
            pending = requestAnimationFrame(() => {
              pending = null;
              if (lastMove && on) handleMove(lastMove);
            });
          };
          const onDown = (event) => {
            swallow(event);
            if (event.button !== 0) return;
            press = { x: event.clientX, y: event.clientY, dragging: false, pin: pinAt(event.clientX, event.clientY) };
            // Keep the drag ours when it leaves the page.
            try { document.documentElement.setPointerCapture(event.pointerId); } catch {}
          };
          const onUp = (event) => {
            swallow(event);
            if (!press) return;
            const { dragging, pin } = press;
            const box = dragging ? areaFrom(event) : null;
            press = null;
            place(area, null);
            try { document.documentElement.releasePointerCapture(event.pointerId); } catch {}
            // Before the mark, so the panel keeps the comment it had open.
            send("up");
            if (box) {
              const elements = blocksIn(new DOMRect(box.left, box.top, box.width, box.height));
              elements.length ? addMark(elements, box) : addArea(box);
            }
            else if (pin !== null) send("open", { id: pin });
            else addMark(blockAt(document.elementFromPoint(event.clientX, event.clientY) || event.target));
          };
          const onLeave = (event) => { if (!event.relatedTarget && !press) setHover(null); };
          const onKey = (event) => {
            if (event.key !== "Escape" || event.isComposing || event.keyCode === 229) return;
            swallow(event);
            send("escape");
          };
          let removeStyle = null;
          const cursor = () => {
            const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="30" height="30"><path d="M3 27V15A12 12 0 1 1 15 27Z" fill="${color}" stroke="white" stroke-width="2"/></svg>`;
            return `url("data:image/svg+xml,${encodeURIComponent(svg)}") 3 27, crosshair`;
          };
          const listeners = [
            ["pointerdown", onDown], ["pointermove", onMove], ["pointerup", onUp], ["click", swallow],
            ["dblclick", swallow], ["auxclick", swallow], ["mousedown", swallow], ["mouseup", swallow],
            ["contextmenu", swallow], ["dragstart", swallow], ["selectstart", swallow], ["keydown", onKey],
          ];
          const start = (accent) => {
            // Only a plain colour: it goes into a style and an SVG.
            if (typeof accent === "string" && /^(#[0-9a-f]{3,8}|rgba?\([\d.,\s%]+\))$/i.test(accent)) color = accent;
            if (on) return;
            on = true;
            build();
            removeStyle = addStyle(document, `*, *::before, *::after { cursor: ${cursor()} !important; user-select: none !important; -webkit-user-select: none !important; }`);
            for (const [type, listener] of listeners) window.addEventListener(type, listener, true);
            document.addEventListener("mouseout", onLeave, true);
            window.addEventListener("scroll", redraw, true);
            window.addEventListener("resize", redraw);
            document.documentElement.appendChild(overlay);
            for (const mark of marks.values()) attach(mark);
            retries = 0;
            redraw();
          };
          const stop = () => {
            if (!on) return;
            on = false;
            for (const mark of marks.values()) detach(mark);
            clearTimeout(retry);
            retry = 0;
            for (const [type, listener] of listeners) window.removeEventListener(type, listener, true);
            document.removeEventListener("mouseout", onLeave, true);
            window.removeEventListener("scroll", redraw, true);
            window.removeEventListener("resize", redraw);
            removeStyle?.();
            removeStyle = null;
            overlay?.remove();
            cancelAnimationFrame(frame);
            if (pending) cancelAnimationFrame(pending);
            frame = 0;
            pending = press = hover = lastMove = overlay = root = null;
          };
          return { start, stop, forget, number, redraw };
"""


# Print shell: its own sandbox allows the print dialog; its CSP runs only this script.
_PRINT_SCRIPT = r"""
(() => {
  let started = false;
  const tell = (type) => parent.postMessage({ source: "unsloth-print", type }, "*");
  addEventListener("message", (event) => {
    const data = event.data;
    if (started || event.source !== parent || !data || data.type !== "unsloth:browser-print" || typeof data.html !== "string") return;
    started = true;
    const copy = new DOMParser().parseFromString(data.html, "text/html");
    for (const node of copy.querySelectorAll("script, iframe, frame, frameset, object, embed, meta[http-equiv]")) node.remove();
    for (const node of copy.querySelectorAll("*")) {
      for (const attribute of [...node.attributes]) if (/^on/i.test(attribute.name)) node.removeAttribute(attribute.name);
    }
    // Lazy images below the fold would print empty.
    for (const image of copy.querySelectorAll("img[loading]")) image.removeAttribute("loading");
    document.replaceChild(document.adoptNode(copy.documentElement), document.documentElement);
    const settled = (element) => new Promise((resolve) => {
      element.addEventListener("load", resolve, { once: true });
      element.addEventListener("error", resolve, { once: true });
    });
    const waits = [
      ...[...document.querySelectorAll('link[rel~="stylesheet"]')].filter((link) => !link.sheet).map(settled),
      ...[...document.images].filter((image) => !image.complete).map(settled),
      document.fonts ? document.fonts.ready : null,
    ];
    Promise.race([Promise.all(waits), new Promise((resolve) => setTimeout(resolve, 5000))]).then(() => {
      setTimeout(() => {
        try {
          print();
        } finally {
          tell("printed");
        }
      }, 50);
    });
  });
  tell("ready");
})();
"""
_PRINT_HTML = (
    '<!doctype html><html><head><meta charset="utf-8"></head><body><script>'
    + _PRINT_SCRIPT
    + "</script></body></html>"
)
_PRINT_CSP = (
    "default-src 'none'; "
    f"script-src 'sha256-{base64.b64encode(hashlib.sha256(_PRINT_SCRIPT.encode()).digest()).decode()}'; "
    "style-src 'unsafe-inline' https: data: blob:; "
    "img-src https: data: blob:; "
    "font-src https: data: blob:; "
    "media-src https: data: blob:; "
    "base-uri http: https:; "
    "form-action 'none'; "
    f"frame-ancestors {_FRAME_ANCESTORS}; "
    "upgrade-insecure-requests; "
    "sandbox allow-scripts allow-modals; "
    "treat-as-public-address"
)


class BrowserFetchRequest(BaseModel):
    url: str = Field(..., min_length = 1, max_length = 8192)
    method: Literal["GET", "POST"] = "GET"
    body: Optional[str] = Field(default = None, max_length = 1024 * 1024)
    # favicon callers can lower the 50 MB fetch cap.
    max_bytes: Optional[int] = Field(default = None, ge = 1, le = _MAX_BROWSER_FETCH_BYTES)
    error_page: bool = False
    # The page a tab navigation came from; None for a typed address.
    initiator: Optional[str] = Field(default = None, max_length = 8192)
    # "omit" for a page's subresources (favicons): no cookies sent or kept.
    credentials: Literal["include", "omit"] = "include"
    block_ads: bool = False
    block_harmful: bool = False


_BOMS = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


# headers may name UTF-16; meta labels map it to UTF-8 through the shared table.
_HEADER_CODECS = {
    **_WHATWG_CHARSET_CODECS,
    **dict.fromkeys(
        "csunicode iso-10646-ucs-2 ucs-2 unicode unicodefeff utf-16 utf-16le".split(), "utf-16"
    ),
    "unicodefffe": "utf-16-be",
    "utf-16be": "utf-16-be",
    "latin-1": "cp1252",
}


def _codec(label: Optional[str], table: dict = _HEADER_CODECS) -> Optional[str]:
    return table.get(label.strip().lower()) if label else None


def _raw_codec(label: Optional[str]) -> Optional[str]:
    codec = _codec(label)
    if codec or not label:
        return codec
    try:
        return codecs.lookup(label).name
    except (LookupError, ValueError):
        return None


def _decode_html(raw: bytes, charset: Optional[str]) -> str:
    # byte order marks override declared charsets, matching browsers.
    for bom, codec in _BOMS:
        if raw.startswith(bom):
            return raw.decode(codec, errors = "replace")
    labelled = _codec(charset)
    if labelled is None:
        labelled = _sniff_meta_charset(raw[:4096], "text/html")
    if labelled:
        return raw.decode(labelled, errors = "replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        pass
    # browsers use U+FFFD for bad bytes in labelled pages and windows-1252 for unlabelled pages.
    return raw.decode("cp1252", errors = "replace")


def _attr(match: "re.Match[str] | None") -> Optional[str]:
    if not match:
        return None
    return _html.unescape(next(group for group in match.groups() if group is not None))


def _join(base: str, href: str) -> Optional[str]:
    """return None when ``urljoin`` cannot parse an address such as ``http://[bad``."""
    try:
        return urljoin(base, href.strip())
    except ValueError:
        return None


def _live_tags(page: str) -> Callable[["re.Match[str]"], bool]:
    spans: list[tuple[int, int]] = []
    starts: list[int] = []
    scanned = False

    def live(match: "re.Match[str]") -> bool:
        nonlocal scanned
        # Lazy: most pages have no <base> or refresh/CSP meta.
        if not scanned:
            spans.extend(_inert_spans(page, tags = False))
            starts.extend(begin for begin, _ in spans)
            scanned = True
        at = bisect.bisect_right(starts, match.start()) - 1
        return at < 0 or match.start() >= spans[at][1]

    return live


def _prepare_page(page: str, url: str) -> tuple[str, Optional[str], Optional[dict]]:
    """base_url is None when the page declares no base."""
    base_url = None
    live = _live_tags(page)
    for match in _BASE_TAG_RE.finditer(page):
        if not live(match):
            continue
        href = _attr(_ATTR_HREF_RE.search(match.group(0)))
        # href="" is a base too, frozen at the document's URL (HTML: the base element).
        if href is not None:
            base_url = _join(url, href) or url
            break
    refresh = None

    def strip(match: "re.Match[str]") -> str:
        nonlocal refresh
        tag = match.group(0)
        if tag[1:5].lower() == "base":
            return "" if live(match) else tag
        equiv = _HTTP_EQUIV_RE.search(tag)
        if not equiv:
            return tag
        name = equiv.group(1).lower()
        if name in ("content-security-policy", "refresh") and not live(match):
            return tag
        # The page's CSP doesn't fit the sandbox; a refresh would navigate the frame.
        if name == "content-security-policy":
            return ""
        if name == "refresh":
            parsed = _REFRESH_RE.match(_attr(_CONTENT_ATTR_RE.search(tag)) or "")
            if parsed and parsed.group(2) and refresh is None:
                delay = float(parsed.group(1))
                target = _join(base_url or url, parsed.group(2))
                if delay <= _MAX_REFRESH_DELAY_S and target:
                    refresh = {"delay": delay, "url": target}
            return ""
        return tag

    return _BASE_OR_META_TAG_RE.sub(strip, page), base_url, refresh


# Send only to unsloth.ai hosts, whose Cloudflare skips the bot challenge for it.
_STUDIO_HEADERS = {"X-Unsloth-Studio": "1"}


def _studio_headers(host: str) -> dict:
    host = host.lower().rstrip(".")
    return _STUDIO_HEADERS if host == "unsloth.ai" or host.endswith(".unsloth.ai") else {}


def _integrity_ok(body: bytes, integrity: str) -> bool:
    """Whether ``body`` matches the tag's SRI ``integrity``; inlining drops the attribute, so check here."""
    hashes: dict[str, list[str]] = {}
    for token in integrity.split():
        algorithm, _, value = token.partition("-")
        algorithm = algorithm.lower()
        if algorithm in _SRI_ALGORITHMS and value:
            hashes.setdefault(algorithm, []).append(value.split("?", 1)[0])
    if not hashes:
        # No metadata the browser understands: it loads the script unchecked.
        return True
    algorithm = max(hashes, key = _SRI_ALGORITHMS.index)
    digest = base64.b64encode(hashlib.new(algorithm, body).digest()).decode("ascii")
    return any(hmac.compare_digest(digest, value) for value in hashes[algorithm])


def _fresh_for(cache_control: Optional[str], age: Optional[str]) -> float:
    """Seconds a response may be reused by this shared cache; ``private``/``no-cache`` rule it out."""
    directives = (cache_control or "").lower()
    if any(word in directives for word in ("no-store", "no-cache", "private")):
        return 0
    lifetimes = dict((name.lower(), int(value)) for name, value in _MAX_AGE_RE.findall(directives))
    lifetime = lifetimes.get("s-maxage", lifetimes.get("max-age", 0))
    try:
        lifetime -= max(int(age or 0), 0)
    except ValueError:
        pass
    return float(min(max(lifetime, 0), _MODULE_CACHE_TTL_S))


def _module_cached(key: tuple[str, str, bool, str]) -> tuple[bool, Optional[str]]:
    with _MODULE_CACHE_LOCK:
        hit = _MODULE_CACHE.get(key)
        if hit is None or time.monotonic() >= hit[0]:
            return False, None
        _MODULE_CACHE.move_to_end(key)
        return True, hit[1]


def _cache_module(key: tuple[str, str, bool, str], code: Optional[str], fresh_for: float) -> None:
    global _module_cache_chars
    size = len(code or "")
    if fresh_for <= 0 or size > _MODULE_CACHE_CHARS // 4:
        return
    with _MODULE_CACHE_LOCK:
        old = _MODULE_CACHE.pop(key, None)
        if old is not None:
            _module_cache_chars -= len(old[1] or "")
        _MODULE_CACHE[key] = (time.monotonic() + fresh_for, code)
        _module_cache_chars += size
        while (
            len(_MODULE_CACHE) > _MODULE_CACHE_ENTRIES or _module_cache_chars > _MODULE_CACHE_CHARS
        ):
            _, (_, dropped) = _MODULE_CACHE.popitem(last = False)
            _module_cache_chars -= len(dropped or "")


def _fetch_module(
    url: str,
    integrity: str,
    credentials: bool,
    deadline: float,
    cancel_event: Optional[threading.Event],
    user_agent: str = _DEFAULT_BROWSER_UA,
    refuses: Optional[Callable[[str], bool]] = None,
) -> Optional[str]:
    """A self-contained module's code, safe to inline; None to leave its tag alone."""
    key = (url, integrity, credentials, user_agent)
    found, code = _module_cached(key)
    if found:
        return code
    meta: dict = {}
    try:
        error, body, content_type = _fetch_url_raw(
            url,
            timeout = _MODULE_TIMEOUT_S,
            extra_headers = {"User-Agent": user_agent, "Accept": "*/*"},
            deadline = deadline,
            raw_bytes_max = _MAX_MODULE_BYTES,
            meta_out = meta,
            cancel_event = cancel_event,
            host_headers = _studio_headers,
            on_redirect = lambda to, *_: "Blocked" if refuses and refuses(to) else None,
            proxy_hostname = True,
        )
    except Exception as exc:
        logger.warning("browser_module_fetch_failed", error = type(exc).__name__)
        return None
    if error is not None or not isinstance(body, bytes):
        return None
    # Redirected to http: tamperable, and the frame's upgrade-insecure-requests wouldn't run it either.
    if not str(meta.get("url") or url).lower().startswith("https://"):
        return None
    code = None
    allow_origin = (meta.get("allow_origin") or "").strip()
    # ACAO * or null already loads from the sandbox (where SRI is enforced too).
    loads_itself = allow_origin in ("*", "null") and not credentials
    if content_type in _JS_TYPES and not loads_itself and _integrity_ok(body, integrity):
        # Browsers decode module scripts as UTF-8 whatever the header says.
        text = body.decode("utf-8", errors = "replace")
        # Imports would resolve against the page; "<!--" then "<script" keeps an inline tag open.
        if not _MODULE_IMPORT_RE.search(text) and not (
            "<!--" in text and _SCRIPT_OPEN_RE.search(text)
        ):
            code = re.sub(r"</(script)", r"<\\/\1", text, flags = re.IGNORECASE)
    # Only the final hop's headers are known, so a redirected answer isn't cached.
    redirected = str(meta.get("url") or url) != url
    fresh_for = 0 if redirected else _fresh_for(meta.get("cache_control"), meta.get("age"))
    _cache_module(key, code, fresh_for)
    return code


def _comment_end(page: str, start: int) -> int:
    """End of the comment whose text is at start, or -1; "<!-->", "<!--->", "--!>" end it too (WHATWG 13.2.5.43-52)."""
    if page.startswith(">", start):
        return start + 1
    if page.startswith("->", start):
        return start + 2
    close = page.find("--", start)
    while close >= 0:
        if page.startswith(">", close + 2):
            return close + 3
        if page.startswith("!>", close + 2):
            return close + 4
        close = page.find("--", close + 1)
    return -1


def _inert_spans(page: str, tags: bool = True) -> list[tuple[int, int]]:
    """Spans that are text, not markup; tags=True adds each tag's own span, since attributes are text."""
    spans: list[tuple[int, int]] = []
    at = 0
    while match := _INERT_START_RE.search(page, at):
        if match.group(0).startswith("<!--"):
            end = _comment_end(page, match.end())
            end = len(page) if end < 0 else end
            spans.append((match.start(), end))
        elif match.group(1) is None:
            end = match.end()
            if tags:
                spans.append((match.start(), end))
        elif match.group(1).lower() == "template":
            close = _template_close(page, match.end())
            end = close.end() if close else len(page)
            spans.append((match.end(), close.start() if close else len(page)))
        else:
            name = match.group(1).lower()
            close = (
                None if name == "plaintext" else _CLOSING_TAG_RES[name].search(page, match.end())
            )
            end = close.end() if close else len(page)
            spans.append((match.end(), close.start() if close else len(page)))
        at = max(end, match.end())
    return spans


def _template_close(page: str, start: int) -> "Optional[re.Match[str]]":
    depth = 1
    at = start
    while match := _TEMPLATE_SCAN_RE.search(page, at):
        text = match.group(0)
        name = (match.group(1) or "").lower()
        if text.startswith("<!--"):
            at = _comment_end(page, match.end())
            if at < 0:
                return None
        # Not a prefix test: the ordinary-tag branch also matches </template-card>.
        elif _TEMPLATE_CLOSE_RE.match(page, match.start()):
            depth -= 1
            if depth == 0:
                return match
            at = match.end()
        elif name == "template":
            depth += 1
            at = match.end()
        elif not name:
            at = match.end()
        elif name == "plaintext":
            return None
        else:
            close = _CLOSING_TAG_RES[name].search(page, match.end())
            if not close:
                return None
            at = close.end()
    return None


def _open_tag(script: str) -> str:
    """A script element's start tag, from a match of _MODULE_SCRIPT_RE."""
    return script[: script.lower().rindex("</script")].rstrip()


def _script_attrs(open_tag: str) -> list[tuple[str, str, str]]:
    """A ``<script ...>`` start tag's attributes as ``(lowercase name, value, source text)``."""
    attrs = []
    for match in _TAG_ATTR_RE.finditer(open_tag, len("<script"), len(open_tag) - 1):
        if match.group(1) is None:
            continue
        value = next((group for group in match.groups()[1:] if group is not None), "")
        attrs.append((match.group(1).lower(), _html.unescape(value), match.group(0)))
    return attrs


def _inline_module_scripts(
    page: str,
    base_url: str,
    cancel_event: Optional[threading.Event] = None,
    user_agent: str = _DEFAULT_BROWSER_UA,
    refuses: Optional[Callable[[str], bool]] = None,
) -> str:
    """Inline the page's self-contained module scripts, which the sandbox can't load itself."""
    tags: list[tuple[re.Match[str], str, str, bool]] = []
    inert: Optional[list[tuple[int, int]]] = None
    for match in _MODULE_SCRIPT_RE.finditer(page):
        attrs: dict[str, str] = {}
        for name, value, _text in _script_attrs(_open_tag(match.group(0))):
            # The first of a repeated attribute is the one that counts.
            attrs.setdefault(name, value)
        if attrs.get("type", "").strip().lower() != "module":
            continue
        src = attrs.get("src")
        url = _join(base_url, src) if src else None
        if not url or not url.lower().startswith("https://"):
            continue
        # Left as it is, for the frame to refuse.
        if refuses and refuses(url):
            continue
        # A tag inside text (comment, textarea, style...) stays; inlined code could end that element.
        if inert is None:
            inert = _inert_spans(page)
        at = bisect.bisect_right(inert, (match.start(), len(page))) - 1
        if at >= 0 and inert[at][0] <= match.start() < inert[at][1]:
            continue
        credentials = attrs.get("crossorigin", "").strip().lower() == "use-credentials"
        tags.append((match, url, attrs.get("integrity", ""), credentials))
        if len(tags) == _MAX_INLINED_MODULES:
            break
    if not tags:
        return page
    deadline = time.monotonic() + _MODULE_TIMEOUT_S
    codes = list(
        _MODULE_POOL.map(
            lambda tag: _fetch_module(*tag[1:], deadline, cancel_event, user_agent, refuses), tags
        )
    )
    parts: list[str] = []
    end = 0
    room = _MAX_BROWSER_HTML_BYTES - len(page.encode("utf-8"))
    for (match, *_), code in zip(tags, codes):
        size = len(code.encode("utf-8")) if code is not None else 0
        if code is None or size > room:
            continue
        room -= size
        kept = (
            text
            for name, _value, text in _script_attrs(_open_tag(match.group(0)))
            if name not in _FETCH_ATTRS
        )
        open_tag = "".join(["<script", *(" " + text for text in kept), ">"])
        parts += [page[end : match.start()], open_tag, code, "</script>"]
        end = match.end()
    parts.append(page[end:])
    return "".join(parts)


def _site(url: str) -> Optional[str]:
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not host:
        return None
    # With the scheme: the http form of a host is another site to its https one.
    return f"{parsed.scheme}://{host.rstrip('.').lower()}"


_HARMFUL_SITE = "Blocked: this site is on a list of harmful sites."


def _listed_name(url: str) -> Optional[str]:
    try:
        host = unquote(urlsplit(url).hostname or "")
    except ValueError:
        return None
    try:
        return normalize_domain(host)
    except ValueError:
        # Not a valid domain (my_ad.ads.example), but still matched by its suffixes.
        return host


def _harmful(request: BrowserFetchRequest, url: str) -> Optional[str]:
    if not request.block_harmful:
        return None
    host = _listed_name(url)
    lists = browser_blocklists.current()
    return _HARMFUL_SITE if host and lists and lists.harmful(host) else None


def _page_block(request: BrowserFetchRequest, url: str) -> dict:
    if not (request.block_ads or request.block_harmful):
        return {}
    lists = browser_blocklists.current()
    host = _listed_name(url)
    if lists is None or not host:
        return {}
    listed = lists.refuser(host, request.block_ads, request.block_harmful)
    return {
        "block": {"version": lists.version, "rules": lists.rules_for(host)},
        "refuses": lambda script: listed(_listed_name(script) or ""),
    }


def _fetch(
    request: BrowserFetchRequest,
    cancel_event: threading.Event,
    subject: Optional[str] = None,
    user_agent: str = _DEFAULT_BROWSER_UA,
) -> tuple[Optional[str], bytes, str, dict]:
    meta: dict = {}
    if request.block_ads or request.block_harmful:
        browser_blocklists.prepare()
    if error := _harmful(request, request.url):
        return error, b"", "", meta
    jar = None if request.credentials == "omit" else subject
    site = None if request.initiator is None else (_site(request.initiator) or "")
    at = {"url": request.url, "method": request.method, "cross": False}

    def mark_cross() -> None:
        # Same host = same site (no public suffix list); once cross-site, stays so (tainted origin).
        at["cross"] = at["cross"] or (site is not None and site != _site(at["url"]))

    def host_headers(host: str) -> dict:
        headers = dict(_studio_headers(host))
        if jar is not None:
            cookies = cookie_header(jar, at["url"], cross_site = at["cross"], method = at["method"])
            if cookies:
                headers["Cookie"] = cookies
        return headers

    def on_redirect(url: str, method: str, _has_body: bool, headers) -> Optional[str]:
        if jar is not None:
            store_cookies(jar, at["url"], headers)
        at["url"], at["method"] = url, method
        mark_cross()
        return _harmful(request, url)

    mark_cross()

    error, body, content_type = _fetch_url_raw(
        request.url,
        timeout = _FETCH_TIMEOUT_S,
        extra_headers = {
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        },
        deadline = time.monotonic() + _FETCH_TIMEOUT_S,
        raw_bytes_max = request.max_bytes or _MAX_BROWSER_FETCH_BYTES,
        post_data = (request.body or "").encode() if request.method == "POST" else None,
        meta_out = meta,
        cancel_event = cancel_event,
        host_headers = host_headers,
        error_page = request.error_page,
        on_redirect = on_redirect,
        proxy_hostname = True,
    )
    body = body if isinstance(body, bytes) else b""
    if jar is not None:
        final_url = meta.get("url") or at["url"]
        store_cookies(jar, final_url, meta.get("headers"))
        # Only _build_response's HTML branch reads the cookie state.
        if _is_html(body, content_type):
            meta["cookies_version"], meta["cookies"], meta["site_cookies"] = site_cookie_state(
                jar, final_url
            )
    return error, body, content_type, meta


def _is_html(body: bytes, content_type: str) -> bool:
    looks_html = not content_type and body[:512].removeprefix(
        codecs.BOM_UTF8
    ).lstrip().lower().startswith((b"<!doctype html", b"<html"))
    return content_type in _HTML_TYPES or looks_html


def _attachment_name(meta: dict) -> Optional[str]:
    """server-provided download name reduced to a bare file name."""
    name = meta.get("filename")
    if not isinstance(name, str):
        return None
    name = re.sub(r"[\x00-\x1f\x7f]", "", name.replace("\\", "/").rsplit("/", 1)[-1]).strip()[:255]
    return name if name.strip(".") else None


def _is_attachment(meta: dict) -> bool:
    disposition = next(
        (value for key, value in meta.get("headers") or () if key.lower() == "content-disposition"),
        "",
    )
    return disposition.split(";", 1)[0].strip().lower() == "attachment"


def _build_response(
    url: str,
    error: Optional[str],
    body: bytes,
    content_type: str,
    meta: dict,
    cancel_event: Optional[threading.Event] = None,
    user_agent: str = _DEFAULT_BROWSER_UA,
) -> Response:
    """build the panel response in the fetch pool to keep large pages off the event loop."""
    is_html = _is_html(body, content_type)
    if error is not None and (meta.get("bot_check") or not (is_html and body.strip())):
        # log the host only because page URLs can carry sign-in tokens.
        try:
            host = urlsplit(url).hostname
        except ValueError:
            host = None
        logger.info("browser_fetch_failed", host = host, error = error)
        if meta.get("bot_check"):
            raise HTTPException(status_code = 502, detail = {"message": error, "botCheck": True})
        if limit := _SIZE_LIMIT_RE.search(error):
            raise HTTPException(
                status_code = 502, detail = {"message": error, "sizeLimit": int(limit.group(1))}
            )
        raise HTTPException(status_code = 502, detail = error)

    final_url = meta.get("url") or url
    if is_html and (error is not None or not _is_attachment(meta)):
        if len(body) > _MAX_BROWSER_HTML_BYTES:
            raise HTTPException(
                status_code = 502,
                detail = {
                    "message": f"(page exceeds the {_MAX_BROWSER_HTML_BYTES} byte limit for the panel)",
                    "sizeLimit": _MAX_BROWSER_HTML_BYTES,
                },
            )
        page, own_base, refresh = _prepare_page(_decode_html(body, meta.get("charset")), final_url)
        base_url = own_base or final_url
        page = _inline_module_scripts(page, base_url, cancel_event, user_agent, meta.get("refuses"))
        payload = {
            "url": final_url,
            "base": base_url,
            "ownBase": own_base is not None,
            # Its site answers any origin, the sandbox's too: the page's requests to it stay native.
            "anyOrigin": (meta.get("allow_origin") or "").strip() in ("*", "null"),
            "cookies": meta.get("cookies") or [],
            "cookiesVersion": meta.get("cookies_version"),
            # HttpOnly ones count: the page's requests go through the backend to carry them.
            "siteCookies": meta.get("site_cookies") is True,
            "refresh": refresh,
            "block": meta.get("block"),
            "html": page,
        }
        return Response(
            content = json.dumps(payload, ensure_ascii = False).encode("utf-8"),
            media_type = "application/json",
            headers = {KIND_HEADER: "html"},
        )
    codec = _raw_codec(meta.get("charset"))
    textual = content_type.startswith("text/") or content_type.endswith(
        ("json", "xml", "javascript")
    )
    if textual and codec is None:
        # Labelled UTF-8 below, so decode as a browser would (BOM, else UTF-8, else windows-1252).
        codec = next((bom_codec for bom, bom_codec in _BOMS if body.startswith(bom)), None)
        if codec is None:
            try:
                body.decode("utf-8")
            except UnicodeDecodeError:
                codec = "cp1252"
    if textual and codec and codec != "utf-8":
        # transcode text to UTF-8 to match the response label.
        try:
            body = body.decode(codec, errors = "replace").encode("utf-8")
        except (LookupError, UnicodeError, ValueError):
            pass
    return Response(
        content = body,
        media_type = content_type or "application/octet-stream",
        headers = {
            KIND_HEADER: "raw",
            URL_HEADER: quote(final_url, safe = ":/?#[]@!$&'()*+,;=%~"),
            # never rendered on Studio's origin
            "Content-Security-Policy": "sandbox",
            **({NAME_HEADER: quote(name, safe = "")} if (name := _attachment_name(meta)) else {}),
            **({ATTACHMENT_HEADER: "1"} if _is_attachment(meta) else {}),
        },
    )


class BrowserPageRequest(BaseModel):
    # The page's address as the panel loaded it; the request must be to its origin.
    page: str = Field(..., min_length = 1, max_length = 8192)
    url: str = Field(..., min_length = 1, max_length = 8192)
    method: str = Field(default = "GET", pattern = r"^[A-Za-z]{1,16}$")
    headers: list[tuple[str, str]] = Field(default_factory = list, max_length = 64)
    # Base64.
    body: Optional[str] = Field(default = None, max_length = 4 * (_MAX_PAGE_REQUEST_BODY // 3 + 1))
    # Fetch's redirect mode: "error" fails at a redirect, "manual" stops there (an opaque redirect).
    redirect: Literal["follow", "error", "manual"] = "follow"
    # Fetch's integrity metadata; a body that doesn't match is a network error.
    integrity: str = Field(default = "", max_length = 4096)
    credentials: Literal["omit", "same-origin", "include"] = "same-origin"


def _origin(url: str) -> Optional[tuple[str, str, int]]:
    """``(scheme, host, port)``, the host named as _fetch_url_raw names it to host_headers."""
    try:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        if scheme not in ("http", "https") or not parts.hostname:
            return None
        return (
            scheme,
            normalize_domain(parts.hostname),
            parts.port or (443 if scheme == "https" else 80),
        )
    except (TypeError, ValueError):
        return None


def _cors_safelisted(name: str, value: str) -> bool:
    """Fetch's CORS-safelisted request-header, for the headers a bodiless GET carries."""
    lowered = name.lower()
    unsafe = any(
        (ord(char) < 0x20 and char != "\t") or char in '"():<>?@[\\]{}\x7f' for char in value
    )
    if len(value) > 128:
        return False
    if lowered == "accept":
        return not unsafe
    if lowered in ("accept-language", "content-language"):
        return bool(re.fullmatch(r"[0-9A-Za-z *,.;=-]*", value))
    if lowered == "range":
        return bool(re.fullmatch(r"bytes=[0-9]+-[0-9]*", value))
    if lowered == "content-type":
        essence = value.split(";", 1)[0].strip().lower()
        return not unsafe and essence in (
            "application/x-www-form-urlencoded",
            "multipart/form-data",
            "text/plain",
        )
    return False


def _allowed_header(name: str, value: str) -> bool:
    lowered = name.lower()
    return (
        bool(_HEADER_NAME_RE.fullmatch(name))
        and lowered not in _FORBIDDEN_REQUEST_HEADERS
        and not lowered.startswith(("proxy-", "sec-"))
        and "\r" not in value
        and "\n" not in value
    )


def _page_request(
    request: BrowserPageRequest,
    cancel_event: threading.Event,
    subject: Optional[str] = None,
    user_agent: str = _DEFAULT_BROWSER_UA,
) -> dict:
    """The page's request, made as its browser would make a same-origin one; every status is the page's."""
    origin = _origin(request.page)
    if origin is None or _origin(request.url) != origin:
        raise HTTPException(status_code = 403, detail = "Only requests to the page's own site.")
    method = request.method.upper()
    if method in _FORBIDDEN_METHODS:
        raise HTTPException(status_code = 400, detail = f"{method} is not allowed.")
    body = None
    if request.body is not None and method not in ("GET", "HEAD"):
        try:
            body = base64.b64decode(request.body, validate = True)
        except ValueError:
            raise HTTPException(status_code = 400, detail = "The body is not base64.")
        if len(body) > _MAX_PAGE_REQUEST_BODY:
            raise HTTPException(status_code = 413, detail = "The body is too large.")
    # setRequestHeader combines a repeated name, in any case, into one value, as Headers does.
    own: dict[str, str] = {}
    named: dict[str, str] = {}
    for name, value in request.headers:
        if not _allowed_header(name, value):
            continue
        first = named.setdefault(name.lower(), name)
        own[first] = f"{own[first]}, {value}" if first in own else value
    scheme, host, port = origin
    default_port = 443 if scheme == "https" else 80
    serialized_origin = f"{scheme}://" + (f"[{host}]" if ":" in host else host)
    serialized_origin += "" if port == default_port else f":{port}"
    # Typed addresses can keep non-ASCII text, which no header can carry; a browser sends it encoded.
    page = urlsplit(request.page)
    path = (page.path or "/") + (f"?{page.query}" if page.query else "")
    added = {
        "Referer": serialized_origin + quote(path, safe = ":/?#[]@!$&'()*+,;=%~"),
        "Sec-Fetch-Site": "same-origin",
        "Sec-Fetch-Mode": "cors",
        "Sec-Fetch-Dest": "empty",
    }
    if method not in ("GET", "HEAD"):
        added["Origin"] = serialized_origin
    if "accept" not in named:
        added["Accept"] = "*/*"
    if "accept-language" not in named:
        added["Accept-Language"] = "en-US,en;q=0.9"
    page_headers = {**added, **own}
    # Whether every hop so far stayed on the page's origin. Once one leaves it, only the page's
    # CORS-safelisted headers go on (Range, never Authorization), since the rest would need a preflight
    # this can't make; and it is a CORS request with Origin, "null" after Fetch's redirect-taint.
    jar = None if request.credentials == "omit" else subject
    hops = {
        "same_origin": True,
        "stopped": False,
        "last": origin,
        "origin": serialized_origin,
        "rewritten": False,
        "redirected": False,
        "url": request.url,
    }

    def allowed(allow_origin: Optional[str]) -> bool:
        return (allow_origin or "").strip() in ("*", hops["origin"])

    def on_redirect(url: str, hop_method: str, has_body: bool, headers) -> Optional[str]:
        # Fetch's same-origin mode: cookies go to, and are kept from, the page's origin only.
        if jar is not None and hops["same_origin"]:
            store_cookies(jar, hops["url"], headers)
        hops["url"] = url
        if request.redirect != "follow":
            hops["stopped"] = True
            return "Redirected, and the request asked not to follow."
        # Mixed content: an https page never reads what came over plain http, so that hop is never sent.
        if scheme == "https" and urlsplit(url).scheme.lower() != "https":
            return "Redirected from https to an insecure address."
        # A browser CORS-checks each response from another site, a redirect too, before following it.
        if not hops["same_origin"] and not allowed(headers.get("Access-Control-Allow-Origin")):
            return "Redirected through a site that does not allow it."
        hops["redirected"] = True
        hops["rewritten"] = hops["rewritten"] or hop_method != method
        last, hops["last"] = hops["last"], _origin(url)
        if hops["last"] != last and last != origin:
            hops["origin"] = "null"
        if hops["last"] == origin and hops["same_origin"]:
            return None
        hops["same_origin"] = False
        # We can't preflight, so refuse a cross-origin write before it is sent.
        if hop_method not in ("GET", "HEAD") or has_body:
            return "Redirected a write to another site."
        return None

    def host_headers(current_host: str) -> dict:
        own_headers = page_headers
        if hops["rewritten"]:
            own_headers = {
                name: value
                for name, value in own_headers.items()
                if name.lower() not in _REQUEST_BODY_HEADERS and name != "Origin"
            }
        if not hops["same_origin"]:
            own_headers = {
                **{
                    name: value
                    for name, value in own_headers.items()
                    if _cors_safelisted(name, value)
                },
                "Origin": hops["origin"],
            }
            # The default referrer policy sends another site only the page's origin.
            own_headers["Referer"] = serialized_origin + "/"
        elif jar is not None:
            cookies = cookie_header(jar, hops["url"])
            if cookies:
                own_headers = {**own_headers, "Cookie": cookies}
        return {**_studio_headers(current_host), **own_headers}

    def with_cookie_state(answer: dict) -> dict:
        # Opaque redirects too: the one a sign-in stops at may have set the session.
        if subject is not None:
            answer["cookiesVersion"], answer["cookies"], answer["siteCookies"] = site_cookie_state(
                subject, request.page
            )
        return answer

    meta: dict = {}
    error, raw, _content_type = _fetch_url_raw(
        request.url,
        timeout = _FETCH_TIMEOUT_S,
        extra_headers = {"User-Agent": user_agent},
        deadline = time.monotonic() + _FETCH_TIMEOUT_S,
        raw_bytes_max = _MAX_PAGE_RESPONSE_BYTES,
        post_data = body,
        meta_out = meta,
        cancel_event = cancel_event,
        host_headers = host_headers,
        method = method,
        any_status = True,
        on_redirect = on_redirect,
        proxy_hostname = True,
    )
    if jar is not None and hops["same_origin"]:
        store_cookies(jar, meta.get("url") or hops["url"], meta.get("headers"))
    # "manual" gets an opaque redirect: no status, headers or body reach the page.
    if hops["stopped"] and request.redirect == "manual":
        return with_cookie_state(
            {
                "opaqueRedirect": True,
                "status": 0,
                "statusText": "",
                "url": request.url,
                "headers": [],
                "body": "",
            }
        )
    status = meta.get("status")
    if not isinstance(status, int) or not isinstance(raw, bytes):
        raise HTTPException(status_code = 502, detail = error or "The request failed.")
    if not 200 <= status <= 599:
        raise HTTPException(status_code = 502, detail = f"HTTP {status}.")
    if not _integrity_ok(raw, request.integrity):
        raise HTTPException(status_code = 502, detail = "The body does not match its integrity.")
    final_url = meta.get("url") or request.url
    headers = [
        (name, value)
        for name, value in meta.get("headers") or []
        if name.lower() not in _HIDDEN_RESPONSE_HEADERS
    ]
    # After a cross-site redirect, apply CORS: consent and exposed headers only.
    if not hops["same_origin"]:
        if not allowed(meta.get("allow_origin")):
            raise HTTPException(status_code = 502, detail = "Redirected to another site.")
        exposed = {
            name.strip().lower()
            for header, value in headers
            if header.lower() == "access-control-expose-headers"
            for name in value.split(",")
        }
        # Credentials are never sent, so "*" exposes every header.
        if "*" not in exposed:
            headers = [
                (name, value)
                for name, value in headers
                if name.lower() in _CORS_SAFELISTED_RESPONSE_HEADERS or name.lower() in exposed
            ]
    answer = {
        "status": status,
        "statusText": meta.get("reason") or "",
        "url": final_url,
        "headers": [[name, value] for name, value in headers],
        "body": base64.b64encode(raw).decode("ascii"),
        # Fetch's response.redirected and type: a chain back to the page's origin stays "cors".
        "redirected": hops["redirected"],
        "cors": not hops["same_origin"],
        "cookies": [],
    }
    return with_cookie_state(answer)


def _fetch_and_build(
    request: BrowserFetchRequest,
    cancel_event: threading.Event,
    subject: Optional[str] = None,
    user_agent: str = _DEFAULT_BROWSER_UA,
) -> Response:
    error, body, content_type, meta = _fetch(request, cancel_event, subject, user_agent)
    if error == _HARMFUL_SITE:
        raise HTTPException(status_code = 403, detail = {"message": error, "harmful": True})
    meta.update(_page_block(request, meta.get("url") or request.url))
    return _build_response(request.url, error, body, content_type, meta, cancel_event, user_agent)


async def _run_in_pool(
    pool: ThreadPoolExecutor,
    work,
    request,
    http_request: Request,
    slots = None,
):
    """``work(request, cancel_event)`` in ``pool``, cancelled when the client goes away; ``slots`` bounds the calls queued or running."""
    if slots is not None and not slots.acquire(blocking = False):
        raise HTTPException(status_code = 503, detail = "Too many requests in flight.")
    cancel_event = threading.Event()
    loop = asyncio.get_running_loop()
    if slots is not None:
        held = work

        def work(request, cancel_event):
            try:
                return held(request, cancel_event)
            finally:
                slots.release()

    try:
        task = loop.run_in_executor(pool, work, request, cancel_event)
    except BaseException:
        if slots is not None:
            slots.release()
        raise
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout = _DISCONNECT_POLL_S)
            if done:
                return task.result()
            if await http_request.is_disconnected():
                cancel_event.set()
                raise HTTPException(status_code = 499, detail = "Client closed request")
    finally:
        cancel_event.set()
        # Drain late failures without cancelling queued work, which must release its slot.
        task.add_done_callback(lambda done: None if done.cancelled() else done.exception())


def _page_user_agent(http_request: Request) -> str:
    """The viewer's own browser user agent, which the page's scripts and subresources already report."""
    agent = http_request.headers.get("user-agent") or ""
    if len(agent) <= 512 and _BROWSER_UA_RE.fullmatch(agent):
        return agent
    return _DEFAULT_BROWSER_UA


def _cookie_jar_key(current_subject: str) -> str:
    """Cookie jars key on the immutable account_id: a deleted or renamed account's username can be reused."""
    account = current_account()
    return (
        f"account:{account.account_id}" if account.username == current_subject else current_subject
    )


@router.post("/fetch")
async def browser_fetch(
    request: BrowserFetchRequest,
    http_request: Request,
    current_subject: str = Depends(get_current_subject),
):
    """Fetch a page: HTML as JSON for the shell, anything else raw with its content type."""
    request.url = _normalize_url_scheme(request.url.strip())
    jar_key = _cookie_jar_key(current_subject)
    user_agent = _page_user_agent(http_request)
    return await _run_in_pool(
        _FETCH_POOL,
        lambda request, cancel: _fetch_and_build(request, cancel, jar_key, user_agent),
        request,
        http_request,
        slots = _FETCH_SLOTS,
    )


@router.get("/blocklists")
def browser_blocklists_read(current_subject: str = Depends(get_current_subject)):
    lists = browser_blocklists.current()
    return {"version": lists.version, **lists.packed} if lists else {"version": ""}


@router.post("/request")
async def browser_page_request(
    request: BrowserPageRequest,
    http_request: Request,
    current_subject: str = Depends(get_current_subject),
):
    """A page's fetch or XHR to its own site, which its opaque-origin sandbox can't make (browser_network.py)."""
    jar_key = _cookie_jar_key(current_subject)
    user_agent = _page_user_agent(http_request)
    return await _run_in_pool(
        _REQUEST_POOL,
        lambda request, cancel: _page_request(request, cancel, jar_key, user_agent),
        request,
        http_request,
        slots = _PAGE_REQUEST_SLOTS,
    )


class BrowserPageCookie(BaseModel):
    page: str = Field(max_length = 8192)
    key: str = Field(min_length = 2, max_length = 4096)
    value: Optional[str] = Field(default = None, max_length = 8192)
    same_site: Optional[str] = Field(default = None, max_length = 16)


@router.post("/cookie", status_code = 204)
async def browser_page_cookie(
    request: BrowserPageCookie, current_subject: str = Depends(get_current_subject)
):
    """A page's ``document.cookie`` write, so the site sees it on the page's next request."""
    jar_key = _cookie_jar_key(current_subject)
    set_page_cookie(jar_key, request.page, request.key, request.value, request.same_site)
    return Response(status_code = 204)


@router.post("/clear-cookies", status_code = 204)
async def browser_clear_cookies(current_subject: str = Depends(get_current_subject)):
    """Forget the cookies sites set on this account's pages (Clear browsing data)."""
    clear_cookies(_cookie_jar_key(current_subject))
    return Response(status_code = 204)


@router.get("/print", include_in_schema = False)
async def browser_print():
    """Print shell; static and unauthenticated like ``/frame``."""
    return Response(
        content = _PRINT_HTML,
        media_type = "text/html; charset=utf-8",
        headers = {
            "Cache-Control": "no-store",
            "Content-Security-Policy": _PRINT_CSP,
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/frame", include_in_schema = False)
async def browser_frame():
    """Sandbox shell. No auth (like the artifact frame): it is static and the page can see its URL."""
    return Response(
        content = _FRAME_HTML,
        media_type = "text/html; charset=utf-8",
        headers = {
            "Cache-Control": "no-store",
            "Content-Security-Policy": _FRAME_CSP,
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/annotate.js", include_in_schema = False)
async def browser_annotate_script():
    """The page shell's annotate code, sent into a page when annotate mode turns on; static like ``/frame``."""
    return Response(
        content = _ANNOTATE_JS,
        media_type = "text/javascript; charset=utf-8",
        headers = {
            "Cache-Control": "no-cache",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        },
    )
