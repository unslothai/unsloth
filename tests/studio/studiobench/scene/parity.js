// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Structure and text only; normalisations come from a base-vs-base null control.

(() => {
  if (window.__sb && window.__sb.parity) return;
  window.__sb = window.__sb || {};

  const VOLATILE_ATTRS = new Set([
    "id", "for", "aria-controls", "aria-labelledby", "aria-describedby", "aria-activedescendant",
    "style", "data-radix-scroll-area-viewport", "data-testid-instance",
    "data-thread-id", "data-message-id", "data-attachment-id", "data-part-id", "data-run-id",
    "data-tool-call-id", "data-checkpoint-id",
  ]);

  const ID_ATTR_RE = /^data-[a-z0-9-]+-id$/;
  const isVolatile = (name) => VOLATILE_ATTRS.has(name) || ID_ATTR_RE.test(name);

  // These containment hints depend on scroll position.
  const IGNORED_ATTRS = new Set(["data-react-checksum", "data-reactroot", "data-reply-paint", "data-row-distant"]);

  const VIRTUALIZATION_ATTRS = new Set(["aria-posinset", "aria-setsize"]);

  const URL_ATTRS = new Set(["src", "href", "srcset", "action", "poster", "data-src", "formaction"]);

  const ID_RE = /\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b|\b[0-9a-f]{16,}\b/gi;

  const normUrl = (s) =>
    (s || "")
      .replace(/^blob:[^\s]*$/i, "#BLOB")
      .replace(/^data:([^;,]*)[^\s]*$/i, "#DATA:$1")
      .replace(/\b[a-z]+:\/\/[^/\s]+/gi, "")
      .replace(ID_RE, "#ID");

  // Token rates are wall-clock; the unit is kept so a lost badge still shows.
  const normText = (s) =>
    (s || "")
      .replace(/\b\d+(?:[,.]\d+){0,4}\s?tok\/s\b/gi, "#R tok/s")
      .replace(/\b\d+(\.\d+)?\s?(ms|s|sec|secs|second|seconds|min|mins|minute|minutes|hour|hours|day|days)\b/gi, "#T")
      .replace(/\b(just now|a few seconds ago|yesterday)\b/gi, "#T")
      .replace(/\b\d{1,2}:\d{2}(:\d{2})?\s?(am|pm)?\b/gi, "#T")
      .replace(ID_RE, "#ID")
      .replace(/\s+/g, " ")
      .trim();

  const hash = (str) => {
    let h = 0x811c9dc5;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = (h + ((h << 1) + (h << 4) + (h << 7) + (h << 8) + (h << 24))) >>> 0;
    }
    return h.toString(16).padStart(8, "0");
  };

  const attrValue = (el, name) => {
    const raw = el.getAttribute(name);
    if (URL_ATTRS.has(name)) return normUrl(raw);
    return normText(raw);
  };

  const FENCE_ATTR = "data-streamdown";
  const FENCE_ROOT = "code-block";
  const FENCE_BODY = "code-block-body";
  const FENCE_DEFERRED_ATTR = "data-unsloth-fence-deferred";
  const FENCE_MARKER = "<!fence>";

  const FENCE_LINE = "\u0001";
  const fenceText = (raw) => {
    const s = raw || "";
    const lines = s.includes(FENCE_LINE)
      ? s
          .split(FENCE_LINE)
          .filter((line, k) => k > 0 || line !== "")
          .map((line) => line.replace(/\r?\n/g, ""))
      : s.split(/\r?\n/);
    // Not normText: inside code, durations, timestamps and ids are content.
    return lines.join("\n").replace(/\n+$/, "");
  };

  const walkParts = (root, dropAttrs, elide, fences) => {
    if (!root) return [];
    const parts = [];
    let fence = null;
    let inBody = false;
    const walk = (el, depth) => {
      if (depth > 40) { parts.push("<!depth-cap>"); return; }
      if (elide && elide.has(el)) {
        parts.push(
          "<!in-flight " + el.tagName.toLowerCase() +
          " role=" + ((el.getAttribute && el.getAttribute("data-role")) || "?") + ">"
        );
        return;
      }
      let opened = false;
      let bodyHere = false;
      if (fences && el.getAttribute) {
        const role = el.getAttribute(FENCE_ATTR);
        if (fence === null && role === FENCE_ROOT) {
          fence = {
            start: parts.length,
            latched: el.getAttribute(FENCE_DEFERRED_ATTR) !== "true",
            lang: el.getAttribute("data-language"),
            all: "",
            body: null,
          };
          opened = true;
        } else if (fence !== null && !inBody && role === FENCE_BODY) {
          if (fence.body === null) fence.body = "";
          inBody = true;
          bodyHere = true;
        }
      }
      parts.push("<" + el.tagName.toLowerCase());
      const names = [];
      for (const attr of el.attributes) {
        if (IGNORED_ATTRS.has(attr.name)) continue;
        if (dropAttrs && dropAttrs.has(attr.name)) continue;
        names.push(attr.name);
      }
      names.sort();
      for (const name of names) {
        if (isVolatile(name)) {
          parts.push(" " + name + "=*");
        } else {
          parts.push(" " + name + "=" + attrValue(el, name));
        }
      }
      parts.push(">");
      // Join adjacent text nodes first: React splits durations across them.
      let run = "";
      const flush = () => {
        if (!run) return;
        const t = normText(run);
        if (t) parts.push(t);
        run = "";
      };
      for (const child of el.childNodes) {
        if (child.nodeType === 3) {
          const v = child.nodeValue == null ? "" : child.nodeValue;
          run += v;
          if (fence !== null) {
            fence.all += v;
            if (inBody) fence.body += v;
          }
        } else if (child.nodeType === 1) {
          flush();
          if (fence !== null && inBody && el.tagName === "CODE") fence.body += FENCE_LINE;
          walk(child, depth + 1);
        }
      }
      flush();
      parts.push("</" + el.tagName.toLowerCase() + ">");
      if (bodyHere) inBody = false;
      if (opened) {
        fences.push({
          start: fence.start,
          end: parts.length,
          latched: fence.latched,
          lang: fence.lang,
          text: fenceText(fence.body === null ? fence.all : fence.body),
        });
        fence = null;
      }
    };
    walk(root, 0);
    return parts;
  };

  const signature = (root, dropAttrs, elide) => walkParts(root, dropAttrs, elide).join("");

  const messageReading = (el) => {
    const marks = [];
    const parts = walkParts(el, undefined, undefined, marks);
    const sig = parts.join("");
    const out = { sig };
    if (marks.length) {
      const rest = [];
      let at = 0;
      const fences = [];
      for (const m of marks) {
        for (let k = at; k < m.start; k++) rest.push(parts[k]);
        rest.push(FENCE_MARKER);
        at = m.end;
        fences.push({
          latched: m.latched,
          lang: m.lang,
          digest: hash(parts.slice(m.start, m.end).join("")),
          text: hash(m.text),
        });
      }
      for (let k = at; k < parts.length; k++) rest.push(parts[k]);
      out.fences = fences;
      out.digest_unfenced = hash(rest.join(""));
    }
    return out;
  };

  const STYLE_CAP = 64;
  const STYLE_PROPS = ["display", "visibility", "pointer-events"];
  const STYLE_SELECTORS = [
    '[data-role]', '[data-slot="reasoning-root"]', '[data-slot="tool-group-root"]',
    ".aui-thread-viewport", ".aui-composer-root", 'button[aria-label="Send message"]',
    'button[aria-label="Stop generating"]', '[data-slot="dialog-content"]', '[role="menu"]',
    "[data-radix-popper-content-wrapper]",
  ];

  const styleProbe = () => {
    const seen = new Set();
    const parts = [];
    let n = 0;
    let capped = false;
    for (const sel of STYLE_SELECTORS) {
      for (const el of document.querySelectorAll(sel)) {
        if (seen.has(el)) continue;
        seen.add(el);
        if (n >= STYLE_CAP) { capped = true; continue; }
        n += 1;
        const cs = window.getComputedStyle(el);
        parts.push(sel + "#" + n);
        for (const prop of STYLE_PROPS) parts.push(":" + prop + "=" + cs.getPropertyValue(prop));
        parts.push(";");
      }
    }
    const sig = parts.join("");
    return { digest: hash(sig), chars: sig.length, elements: n, capped, props: STYLE_PROPS, sig };
  };

  const D = () => (window.__sb.dom || {});

  // No getBoundingClientRect here: it forces content-visibility subtrees to render.
  const VIS = {
    obs: null, mut: null, ever: new Set(), watching: false,
    unplacedSeen: new WeakSet(),
    unplaced: 0,
    index: null,
  };

  const ordinalOf = (el, position) => {
    const owner = el.closest ? el.closest("[aria-posinset]") : null;
    if (owner) {
      const n = Number(owner.getAttribute("aria-posinset"));
      if (Number.isFinite(n)) return n;
    }
    return position;
  };

  const positionIndex = () => {
    if (VIS.index) return VIS.index;
    const nodes = (D().messages && D().messages()) || [];
    const map = new Map();
    for (let i = 0; i < nodes.length; i++) map.set(nodes[i], i + 1);
    VIS.index = map;
    return map;
  };

  const observeOne = (el, position) => {
    if (!VIS.obs) return;
    let ord = ordinalOf(el, typeof position === "number" ? position : null);
    if (ord === null) ord = positionIndex().get(el) || 0;
    // Stamped on the node: at delivery it may be unmounted.
    if (ord > 0) {
      const had = el.__sbOrdinal;
      el.__sbOrdinal = ord;
      if (typeof had === "number" && had !== ord) {
        // Re-observe: IntersectionObserver only delivers on change.
        VIS.obs.unobserve(el);
      }
    } else {
      // Never guess an ordinal, or a recycled row is dropped later.
      if (!VIS.unplacedSeen.has(el)) {
        VIS.unplacedSeen.add(el);
        VIS.unplaced += 1;
      }
    }
    VIS.obs.observe(el);
  };

  const observeAll = () => {
    if (!VIS.obs) return;
    const nodes = (D().messages && D().messages()) || [];
    for (let i = 0; i < nodes.length; i++) observeOne(nodes[i], i + 1);
  };

  const observeAdded = (records) => {
    VIS.index = null;
    for (const rec of records) {
      // A renumbered row arrives as an attribute record, not in addedNodes.
      if (rec.type === "attributes") {
        const t = rec.target;
        if (!t || t.nodeType !== 1) continue;
        if (t.hasAttribute && t.hasAttribute("data-role")) observeOne(t);
        if (t.querySelectorAll) {
          for (const inner of t.querySelectorAll("[data-role]")) observeOne(inner);
        }
        continue;
      }
      const added = rec.addedNodes;
      for (let i = 0; i < added.length; i++) {
        const node = added[i];
        if (!node || node.nodeType !== 1) continue;
        if (node.hasAttribute && node.hasAttribute("data-role")) {
          observeOne(node);
        }
        if (node.querySelectorAll) {
          for (const inner of node.querySelectorAll("[data-role]")) {
            observeOne(inner);
          }
        }
      }
    }
    VIS.index = null;
  };

  window.__sb.parityVisible = {
    watch() {
      try {
        const vp = D().viewport && D().viewport();
        if (!vp) return { visible_attempted: false, reason: "no thread viewport" };
        if (VIS.watching) return { visible_attempted: true, already: true };
        VIS.ever = new Set();
        VIS.unplacedSeen = new WeakSet();
        VIS.unplaced = 0;
        VIS.index = null;
        VIS.obs = new IntersectionObserver((entries) => {
          for (const entry of entries) {
            if (!entry.isIntersecting) continue;
            const ord = entry.target.__sbOrdinal;
            if (typeof ord === "number") VIS.ever.add(ord);
          }
        }, { root: vp, threshold: 0 });
        observeAll();
        VIS.mut = new MutationObserver(observeAdded);
        VIS.mut.observe(vp, {
          childList: true,
          subtree: true,
          attributes: true,
          attributeFilter: ["aria-posinset"],
        });
        VIS.watching = true;
        return { visible_attempted: true, already: false };
      } catch (e) {
        return { visible_attempted: false, reason: String(e) };
      }
    },

    async capture() {
      try {
        if (!VIS.watching) {
          return { visible_attempted: false, reason: "the visibility observer was never installed" };
        }
        // IntersectionObserver computes during rendering.
        await (window.__sbNextPaint
          ? window.__sbNextPaint()
          : new Promise((resolve) => {
              requestAnimationFrame(() => requestAnimationFrame(resolve));
            }));
        const records = VIS.obs.takeRecords();
        for (const entry of records) {
          if (entry.isIntersecting && typeof entry.target.__sbOrdinal === "number") {
            VIS.ever.add(entry.target.__sbOrdinal);
          }
        }
        const dom = D();
        const nodes = (dom.messages && dom.messages()) || [];
        const live = new Set((dom.streamingMessages && dom.streamingMessages()) || []);
        const byOrdinal = {};
        let mounted_ever_visible = 0;
        let ordinal_collisions = 0;
        const collided = [];
        for (let i = 0; i < nodes.length; i++) {
          const el = nodes[i];
          const ord = typeof el.__sbOrdinal === "number" ? el.__sbOrdinal : ordinalOf(el, i + 1);
          if (!VIS.ever.has(ord)) continue;
          mounted_ever_visible += 1;
          const sig = signature(el, VIRTUALIZATION_ATTRS);
          if (Object.prototype.hasOwnProperty.call(byOrdinal, String(ord))) {
            ordinal_collisions += 1;
            if (collided.indexOf(ord) === -1) collided.push(ord);
          }
          byOrdinal[String(ord)] = {
            role: el.getAttribute("data-role") || "?",
            digest: hash(sig),
            chars: sig.length,
            in_flight: live.has(el),
          };
        }
        const ever = [...VIS.ever].sort((a, b) => a - b);
        const generating = dom.generating
          ? Boolean(dom.generating())
          : Boolean(dom.isRunning && dom.isRunning());
        const lastPublishes = dom.lastAssistantPublishesStatus
          ? Boolean(dom.lastAssistantPublishesStatus())
          : false;
        const anyPublishes = dom.statusHookPresent ? Boolean(dom.statusHookPresent()) : true;
        const windowedArm = dom.isWindowed ? Boolean(dom.isWindowed()) : false;
        const probeBlind = lastPublishes ? !windowedArm : !anyPublishes;
        return {
          visible_attempted: true,
          streaming: generating,
          status_hook_present: anyPublishes,
          in_flight_unplaced: Boolean(generating && live.size === 0 && probeBlind),
          ever_visible: ever,
          ever_visible_count: ever.length,
          mounted_ever_visible,
          unmounted_at_capture: ever.length - mounted_ever_visible,
          unplaced_rows: VIS.unplaced,
          ordinal_collisions,
          collided_ordinals: collided.sort((a, b) => a - b),
          messages: byOrdinal,
        };
      } catch (e) {
        return { visible_attempted: false, reason: String(e) };
      }
    },

    stop() {
      try {
        if (VIS.obs) VIS.obs.disconnect();
        if (VIS.mut) VIS.mut.disconnect();
      } catch (e) { /* nothing to do */ }
      VIS.obs = null;
      VIS.mut = null;
      VIS.watching = false;
    },
  };

  window.__sb.parity = {
    normText,
    normUrl,
    signature,
    messageReading,
    hash,

    capture(opts) {
      const want_raw = Boolean(opts && opts.raw);
      try {
        const dom = D();
        const rootFn = dom.threadRoot;
        const found = rootFn ? rootFn() : null;
        const isThread = Boolean(found && found !== document.body &&
                                 found.classList && found.classList.contains("aui-thread-root"));
        const root = found || document.body;
        const nodes = (dom.messages && dom.messages()) || [];
        // The in-flight message is elided: each arm samples a different point.
        const inFlightNodes = (dom.streamingMessages && dom.streamingMessages()) || [];
        const inFlight = new Set(inFlightNodes);
        const running = Boolean(dom.isRunning && dom.isRunning());
        const generating = dom.generating ? Boolean(dom.generating()) : running;
        const lastPublishes = dom.lastAssistantPublishesStatus
          ? Boolean(dom.lastAssistantPublishesStatus())
          : false;
        const anyPublishes = dom.statusHookPresent ? Boolean(dom.statusHookPresent()) : true;
        const windowedArm = dom.isWindowed ? Boolean(dom.isWindowed()) : false;
        const probeBlind = lastPublishes ? !windowedArm : !anyPublishes;
        const whole = signature(root);
        const scaffold = signature(root, undefined, new Set(nodes));
        const messages = [];
        const in_flight = [];
        for (let i = 0; i < nodes.length; i++) {
          const reading = messageReading(nodes[i]);
          const sig = reading.sig;
          const row = {
            i,
            role: nodes[i].getAttribute("data-role") || "?",
            digest: hash(sig),
            chars: sig.length,
          };
          if (reading.fences) {
            row.fences = reading.fences;
            row.digest_unfenced = reading.digest_unfenced;
          }
          if (inFlight.has(nodes[i])) {
            row.in_flight = true;
            in_flight.push(i);
          }
          if (want_raw) row.raw = sig;
          messages.push(row);
        }
        const overlays = [];
        for (const sel of ['[data-slot="dialog-content"]', '[role="menu"]', '[role="dialog"]',
                           ".unsloth-model-selector-menu", "[data-radix-popper-content-wrapper]"]) {
          for (const el of document.querySelectorAll(sel)) {
            const sig = signature(el);
            const row = { sel, digest: hash(sig), chars: sig.length };
            if (want_raw) row.raw = sig;
            overlays.push(row);
          }
        }
        const styles = styleProbe();
        if (!want_raw) delete styles.sig;
        const out = {
          parity_attempted: true,
          root_kind: isThread ? "thread" : "body",
          digest: hash(whole),
          chars: whole.length,
          digest_scaffold: hash(scaffold),
          chars_scaffold: scaffold.length,
          in_flight,
          streaming: running,
          in_flight_unplaced: Boolean(
            generating && inFlightNodes.length === 0 && probeBlind
          ),
          status_hook_present: anyPublishes,
          queued_idle: Boolean(
            (running || (dom.stopQueuedButton ? Boolean(dom.stopQueuedButton()) : false)) &&
              !generating
          ),
          composer_control: dom.runStateControl ? dom.runStateControl() : null,
          messages,
          overlays,
          styles,
          // Mounted index is conversation position only when fully mounted.
          mounted_messages: messages.length,
          thread_total: (dom.threadTotal && dom.threadTotal()) || messages.length,
        };
        if (want_raw) out.raw = whole;
        return out;
      } catch (err) {
        // An empty digest would read as a match.
        return { parity_attempted: false, reason: String(err && err.message ? err.message : err) };
      }
    },
  };
})();
