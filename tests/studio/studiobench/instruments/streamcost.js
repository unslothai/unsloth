// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

(() => {
  if (window.__sb && window.__sb.streamcost) return;
  window.__sb = window.__sb || {};

  const IDLE_GAP_MS = 1500;

  const MAX_SSE_CHUNK_CHARS = 65536;

  const S = {
    sseChunks: 0,
    sseBursts: 0,
    deltaTaskMs: 0,
    blockedMs: 0,
    streamingMs: 0,
    lastSseAt: 0,
    overheadMs: 0,
    decodeCalls: 0,
    everStreamed: false,
    // Never reset by reset(): windows take differences.
    wireChars: 0,
    wireFrames: 0,
    wireParseFailures: 0,
  };
  // Per decoder, so an aborted partial frame cannot glue onto the next.
  const DECODER_STATE = new WeakMap();
  const CARRIED_BY_ID = new Map();
  const MAX_DECODER_HISTORY = 64;
  let DECODER_SEQ = 0;
  const noteCarried = (st) => {
    st.carriedFlushes += 1;
    CARRIED_BY_ID.set(st.id, st.carriedFlushes);
    while (CARRIED_BY_ID.size > MAX_DECODER_HISTORY) {
      CARRIED_BY_ID.delete(CARRIED_BY_ID.keys().next().value);
    }
  };
  const carriedFor = (id) => {
    if (typeof id !== "number") return active.carriedFlushes;
    return CARRIED_BY_ID.get(id) || 0;
  };
  const newState = () => ({
    pending: "",
    markerTail: "",
    carriedFlushes: 0,
    id: (DECODER_SEQ += 1),
  });
  const stateFor = (decoder) => {
    let st = DECODER_STATE.get(decoder);
    if (!st) {
      st = newState();
      DECODER_STATE.set(decoder, st);
    }
    return st;
  };
  let active = newState();
  let markerHold = null;
  const setMarkerTail = (st, frag) => {
    st.markerTail = frag;
    if (frag) markerHold = st;
    else if (markerHold === st) markerHold = null;
  };
  const heldMarkerChars = () =>
    active.markerTail.length +
    (markerHold && markerHold !== active ? markerHold.markerTail.length : 0);
  const MAX_PENDING_CHARS = 262144;

  const SSE_MARKER = "data:";

  const partialMarkerTail = (s) => {
    for (let n = Math.min(SSE_MARKER.length - 1, s.length); n > 0; n -= 1) {
      if (s.endsWith(SSE_MARKER.slice(0, n))) return SSE_MARKER.slice(0, n);
    }
    return "";
  };

  const continuesMarker = (frag, s) => {
    const rest = SSE_MARKER.slice(frag.length);
    const n = Math.min(rest.length, s.length);
    return n > 0 && s.slice(0, n) === rest.slice(0, n);
  };

  const now = () => performance.now();
  const streamingAt = (t) => S.lastSseAt > 0 && t - S.lastSseAt < IDLE_GAP_MS;

  let chainStart = null;
  const closeChain = () => {
    if (chainStart === null) return;
    S.deltaTaskMs += now() - chainStart;
    chainStart = null;
  };
  const chan = new MessageChannel();
  chan.port1.onmessage = closeChain;

  const countDeltaChars = (st, text, carriedMarker) => {
    const carried = st.pending.length > 0 || Boolean(carriedMarker);
    st.pending += text;
    if (st.pending.length > MAX_PENDING_CHARS) {
      S.wireParseFailures += 1;
      st.pending = "";
      return;
    }
    const parts = st.pending.split("\n\n");
    st.pending = parts.pop();
    if (carried && parts.length > 0) noteCarried(st);
    for (const part of parts) {
      const dataLines = [];
      for (const raw of part.split("\n")) {
        const field = raw.trim();
        if (field.startsWith("data:")) dataLines.push(field.slice(5).trim());
      }
      if (dataLines.length === 0) continue;
      const body = dataLines.join("\n").trim();
      if (body === "" || body === "[DONE]") continue;
      try {
        const frame = JSON.parse(body);
        const chunk =
          frame && frame.type === "chunk" && frame.payload && typeof frame.payload === "object"
            ? frame.payload
            : frame;
        const choices = chunk && chunk.choices;
        if (!choices || !choices.length) continue;
        const delta = choices[0].delta || {};
        // reasoning_content arrives beside empty content, so summing is safe.
        const content = typeof delta.content === "string" ? delta.content.length : 0;
        const reasoning =
          typeof delta.reasoning_content === "string" ? delta.reasoning_content.length : 0;
        S.wireChars += content + reasoning;
        S.wireFrames += 1;
      } catch (err) {
        S.wireParseFailures += 1;
      }
    }
  };

  const noteSse = () => {
    S.sseChunks += 1;
    S.everStreamed = true;
    S.lastSseAt = now();
    if (chainStart === null) {
      chainStart = S.lastSseAt;
      S.sseBursts += 1;
      chan.port2.postMessage(0);
    }
  };

  const nativeDecode = TextDecoder.prototype.decode;
  TextDecoder.prototype.decode = function (input, options) {
    const out = nativeDecode.call(this, input, options);
    const t = now();
    S.decodeCalls += 1;
    if (typeof out === "string" && out.length > 0) {
      const st = stateFor(this);
      // Repair a split marker only if this chunk continues it.
      const carriedMarker = Boolean(st.markerTail && continuesMarker(st.markerTail, out));
      const chunk = carriedMarker ? st.markerTail + out : out;
      setMarkerTail(st, "");
      const head = chunk.length <= MAX_SSE_CHUNK_CHARS ? chunk : chunk.slice(0, MAX_SSE_CHUNK_CHARS);
      const looksSse = head.indexOf(SSE_MARKER) >= 0;
      const continuesFrame = st.pending.length > 0;
      if (looksSse || continuesFrame) noteSse();
      if (looksSse || continuesFrame) {
        if (markerHold && markerHold !== st) setMarkerTail(markerHold, "");
        active = st;
        countDeltaChars(st, chunk, carriedMarker);
      } else {
        setMarkerTail(st, partialMarkerTail(chunk));
      }
    }
    S.overheadMs += now() - t;
    return out;
  };

  let lastTick = now();
  const tick = () => {
    const t = now();
    const gap = t - lastTick;
    // Attribute by interval START: a stall is seen only after it ends.
    const wasStreaming = streamingAt(lastTick);
    lastTick = t;
    if (wasStreaming) {
      const f = window.__sb.frames;
      const clamp = f && f.clamp ? f.clamp().clampMs : null;
      S.streamingMs += gap;
      if (clamp !== null && clamp !== undefined) S.blockedMs += Math.max(0, gap - clamp);
    }
    setTimeout(tick, 1);
  };
  setTimeout(tick, 1);

  const replyChars = (force) => {
    if (!force && S.lastSseAt > 0 && now() - S.lastSseAt >= IDLE_GAP_MS) return null;
    const all = document.querySelectorAll('[data-role="assistant"]');
    if (all.length === 0) return null;
    const el = all[all.length - 1];
    return (el.textContent || "").length;
  };

  window.__sb.streamcost = {
    read(elapsedMs) {
      const t = now();
      // Close first: an in-flight chain belongs to this window.
      closeChain();
      const f = window.__sb.frames;
      const clampInfo = f && f.clamp ? f.clamp() : { clampMs: null, reason: "frames.js absent" };
      const out = {
        sse_chunks: S.sseChunks,
        sse_chunks_attempted: true,
        sse_bursts: S.sseBursts,
        decode_calls: S.decodeCalls,
        streaming_observed: S.sseChunks > 0,
        streaming_ms: Math.round(S.streamingMs * 10) / 10,
        streaming_ms_attempted: true,
        delta_task_ms: Math.round(S.deltaTaskMs * 10) / 10,
        delta_task_ms_attempted: true,
        driver_elapsed_ms: elapsedMs === null || elapsedMs === undefined ? null : elapsedMs,
        clamp_ms: clampInfo.clampMs === null ? null : clampInfo.clampMs,
      };
      if (clampInfo.clampMs === null || clampInfo.clampMs === undefined) {
        out.stream_blocked_ms = null;
        out.stream_blocked_ms_reason =
          "no timer clamp was established, so there is no idle floor to subtract: " +
          (clampInfo.reason || "unknown");
      } else {
        out.stream_blocked_ms = Math.round(S.blockedMs * 10) / 10;
        out.stream_blocked_ms_attempted = true;
      }
      S.overheadMs += now() - t;
      out.overhead_ms = Math.round(S.overheadMs * 100) / 100;
      out.overhead_attempted = true;
      this.reset();
      return out;
    },

    wireIntegrity(forId) {
      return {
        failures: S.wireParseFailures,
        pending_chars: active.pending.length + heldMarkerChars(),
        decoder_id: active.id,
        carried_flushes: carriedFor(forId),
      };
    },
    replyChars() {
      return S.wireChars;
    },

    // Never call inside a measured window.
    replyCharsDom(force) {
      const t = now();
      const n = replyChars(Boolean(force));
      S.overheadMs += now() - t;
      return n;
    },

    wireStats() {
      return {
        wire_chars: S.wireChars,
        wire_frames: S.wireFrames,
        wire_parse_failures: S.wireParseFailures,
        wire_pending_chars: active.pending.length + heldMarkerChars(),
      };
    },

    reset() {
      S.sseChunks = 0;
      S.sseBursts = 0;
      S.deltaTaskMs = 0;
      S.blockedMs = 0;
      S.streamingMs = 0;
      S.decodeCalls = 0;
      S.overheadMs = 0;
    },

    __markStreaming() {
      noteSse();
    },
  };
})();
