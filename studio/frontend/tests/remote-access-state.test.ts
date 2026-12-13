// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

// The section pulls in router, motion and hugeicons, so only its pure helpers are tested.
import {
  type ApiRemoteAccessStatus,
  normalizeRemoteAccessStatus,
  remoteAccessAutoStartReadOnly,
  remoteAccessBlockMessage,
  remoteAccessErrorMessage,
  remoteAccessPollDelay,
  remoteAccessRestartAckUrl,
  remoteAccessSelfStopPoll,
  remoteAccessStopDisconnectsOrigin,
  remoteApiOrigin,
} from "../src/features/settings/api/remote-access-state.ts";

const TUNNEL = "https://calm-otter-review.trycloudflare.com";

function apiStatus(
  over: Partial<ApiRemoteAccessStatus> = {},
): ApiRemoteAccessStatus {
  return {
    state: "off",
    // biome-ignore lint/style/useNamingConvention: API schema
    auto_start: false,
    // biome-ignore lint/style/useNamingConvention: API schema
    default_auto_start: false,
    available: true,
    // biome-ignore lint/style/useNamingConvention: API schema
    can_start: true,
    // biome-ignore lint/style/useNamingConvention: API schema
    can_stop: false,
    // biome-ignore lint/style/useNamingConvention: API schema
    streaming_supported: true,
    ...over,
  };
}

test("normalize maps every snake_case field onto its camelCase name", () => {
  const s = normalizeRemoteAccessStatus(
    apiStatus({
      state: "online",
      url: TUNNEL,
      error: null,
      // biome-ignore lint/style/useNamingConvention: API schema
      auto_start: true,
      // biome-ignore lint/style/useNamingConvention: API schema
      default_auto_start: true,
      // biome-ignore lint/style/useNamingConvention: API schema
      allow_tools: true,
      // biome-ignore lint/style/useNamingConvention: API schema
      allow_mcp: true,
      // biome-ignore lint/style/useNamingConvention: API schema
      tool_calls_paused: true,
      available: true,
      // biome-ignore lint/style/useNamingConvention: API schema
      managed_by: "settings",
      // biome-ignore lint/style/useNamingConvention: API schema
      can_start: false,
      // biome-ignore lint/style/useNamingConvention: API schema
      can_stop: true,
      // biome-ignore lint/style/useNamingConvention: API schema
      block_reason: null,
      // biome-ignore lint/style/useNamingConvention: API schema
      password_pending: true,
      // biome-ignore lint/style/useNamingConvention: API schema
      streaming_supported: true,
    }),
  );
  assert.deepEqual(s, {
    state: "online",
    url: TUNNEL,
    error: null,
    autoStart: true,
    defaultAutoStart: true,
    allowTools: true,
    allowMcp: true,
    toolCallsPaused: true,
    available: true,
    managedBy: "settings",
    canStart: false,
    canStop: true,
    blockReason: null,
    passwordPending: true,
    streamingSupported: true,
  });
  for (const [k, v] of Object.entries(s)) {
    assert.notEqual(v, undefined, `${k} normalized to undefined`);
  }
});

test("normalize defaults the optional fields an older backend may omit", () => {
  const s = normalizeRemoteAccessStatus(apiStatus());
  assert.equal(s.url, null);
  assert.equal(s.error, null);
  assert.equal(s.managedBy, null);
  assert.equal(s.blockReason, null);
  assert.equal(s.passwordPending, false);
});

test("passwordPending is strict: only a real true counts", () => {
  for (const raw of [undefined, null, 0, "", "true", 1]) {
    const s = normalizeRemoteAccessStatus(
      // biome-ignore lint/style/useNamingConvention: API schema
      apiStatus({ password_pending: raw as never }),
    );
    assert.equal(
      s.passwordPending,
      false,
      `password_pending=${JSON.stringify(raw)} must not be truthy`,
    );
  }
  assert.equal(
    // biome-ignore lint/style/useNamingConvention: API schema
    normalizeRemoteAccessStatus(apiStatus({ password_pending: true }))
      .passwordPending,
    true,
  );
});

test("poll delay is fast only while a transition is in flight", () => {
  assert.equal(remoteAccessPollDelay(null), 5000);
  for (const state of ["starting", "stopping"] as const) {
    assert.equal(
      remoteAccessPollDelay(normalizeRemoteAccessStatus(apiStatus({ state }))),
      1000,
    );
  }
  for (const state of ["off", "online", "error"] as const) {
    assert.equal(
      remoteAccessPollDelay(normalizeRemoteAccessStatus(apiStatus({ state }))),
      5000,
    );
  }
});

test("remote origin prefers the live tunnel and falls back to the local one", () => {
  assert.equal(remoteApiOrigin(TUNNEL, "http://127.0.0.1:8888"), TUNNEL);
  assert.equal(
    remoteApiOrigin(null, "http://127.0.0.1:8888"),
    "http://127.0.0.1:8888",
  );
  // an empty string is a valid origin from a non-browser context, not a missing value
  assert.equal(remoteApiOrigin(null, ""), "");
});

test("a loopback page with LAN access on shows the LAN address", () => {
  const lan = ["http://192.168.1.24:8888", "http://10.0.0.7:8888"];
  assert.equal(
    remoteApiOrigin(null, "http://127.0.0.1:8888", lan),
    "http://192.168.1.24:8888",
  );
  assert.equal(
    remoteApiOrigin(null, "http://localhost:8888", lan),
    "http://192.168.1.24:8888",
  );
  assert.equal(remoteApiOrigin(TUNNEL, "http://127.0.0.1:8888", lan), TUNNEL);
  assert.equal(
    remoteApiOrigin(null, "http://10.0.0.7:8888", lan),
    "http://10.0.0.7:8888",
  );
  assert.equal(
    remoteApiOrigin(null, "http://127.0.0.1:8888", []),
    "http://127.0.0.1:8888",
  );
});

test("auto-start is read-only with no status, or under Colab ownership", () => {
  assert.equal(remoteAccessAutoStartReadOnly(null), true);
  assert.equal(
    remoteAccessAutoStartReadOnly(
      // biome-ignore lint/style/useNamingConvention: API schema
      normalizeRemoteAccessStatus(apiStatus({ managed_by: "colab" })),
    ),
    true,
  );
  assert.equal(
    remoteAccessAutoStartReadOnly(
      // biome-ignore lint/style/useNamingConvention: API schema
      normalizeRemoteAccessStatus(apiStatus({ block_reason: "colab" })),
    ),
    true,
  );
  assert.equal(
    remoteAccessAutoStartReadOnly(
      // biome-ignore lint/style/useNamingConvention: API schema
      normalizeRemoteAccessStatus(apiStatus({ managed_by: "launch" })),
    ),
    false,
  );
  assert.equal(
    remoteAccessAutoStartReadOnly(normalizeRemoteAccessStatus(apiStatus())),
    false,
  );
});

// A false negative here silently drops the Stop-disconnects warning.

test("stop-disconnects detects the browser sitting on the tunnel origin", () => {
  assert.equal(remoteAccessStopDisconnectsOrigin(TUNNEL, TUNNEL), true);
});

test("stop-disconnects normalizes trailing slashes on both sides", () => {
  assert.equal(remoteAccessStopDisconnectsOrigin(`${TUNNEL}/`, TUNNEL), true);
  assert.equal(remoteAccessStopDisconnectsOrigin(TUNNEL, `${TUNNEL}/`), true);
  assert.equal(
    remoteAccessStopDisconnectsOrigin(`${TUNNEL}///`, `${TUNNEL}/`),
    true,
  );
});

test("stop-disconnects is false for a local browser or a different tunnel", () => {
  assert.equal(
    remoteAccessStopDisconnectsOrigin(TUNNEL, "http://127.0.0.1:8888"),
    false,
  );
  assert.equal(
    remoteAccessStopDisconnectsOrigin(
      TUNNEL,
      "https://other-name.trycloudflare.com",
    ),
    false,
  );
  assert.equal(remoteAccessStopDisconnectsOrigin(null, TUNNEL), false);
  assert.equal(remoteAccessStopDisconnectsOrigin(null, ""), false);
});

test("stop-disconnects does not treat a path prefix as the same origin", () => {
  assert.equal(
    remoteAccessStopDisconnectsOrigin(`${TUNNEL}/settings`, TUNNEL),
    false,
  );
});

test("every block reason the backend can emit has a message", () => {
  // Mirrors utils/remote_access_settings.py's block_reason chain.
  const reasons = [
    "server_starting",
    "admin_password_change_required",
    "explicitly_disabled",
    "launch_managed",
    "colab_managed",
    "colab",
  ];
  for (const reason of reasons) {
    for (const isDesktop of [true, false]) {
      const msg = remoteAccessBlockMessage(reason, isDesktop);
      assert.ok(
        msg && msg.length > 0,
        `no message for ${reason} (desktop=${isDesktop})`,
      );
    }
  }
});

test("the pending-password message is desktop-aware", () => {
  const desktop = remoteAccessBlockMessage(
    "admin_password_change_required",
    true,
  );
  const web = remoteAccessBlockMessage("admin_password_change_required", false);
  assert.notEqual(desktop, web);
  assert.ok(!desktop?.includes("reset-password"));
  assert.ok(web?.includes("reset-password"));
});

test("an unknown or absent reason yields no message", () => {
  assert.equal(remoteAccessBlockMessage(null, false), null);
  assert.equal(remoteAccessBlockMessage("something_new", false), null);
  assert.equal(remoteAccessBlockMessage("", true), null);
});

// After Stop: a fabricated terminal off, ~50ms of "stopping" drain, then the origin dies.
const TERMINAL_OFF = normalizeRemoteAccessStatus(
  apiStatus({
    state: "off",
    // biome-ignore lint/style/useNamingConvention: API schema
    can_start: false,
  }),
);
const DRAINING = normalizeRemoteAccessStatus(
  apiStatus({
    state: "stopping",
    // biome-ignore lint/style/useNamingConvention: API schema
    managed_by: "settings",
    // biome-ignore lint/style/useNamingConvention: API schema
    can_start: false,
  }),
);

test("a teardown frame never overwrites the terminal off of a self-origin stop", () => {
  const settled = remoteAccessSelfStopPoll(DRAINING, true);
  assert.equal(settled.apply, false);
  assert.equal(settled.expectingDisconnect, true);
});

test("a stop that left the connector running takes the card back over", () => {
  const alive = normalizeRemoteAccessStatus(
    apiStatus({
      state: "online",
      url: TUNNEL,
      // biome-ignore lint/style/useNamingConvention: API schema
      managed_by: "settings",
      // biome-ignore lint/style/useNamingConvention: API schema
      can_start: false,
      // biome-ignore lint/style/useNamingConvention: API schema
      can_stop: true,
    }),
  );
  const settled = remoteAccessSelfStopPoll(alive, true);
  assert.equal(settled.apply, true);
  assert.equal(settled.expectingDisconnect, false);
});

test("a stop that failed still surfaces its error", () => {
  const failed = normalizeRemoteAccessStatus(
    apiStatus({ state: "error", error: "cloudflared could not be stopped" }),
  );
  const settled = remoteAccessSelfStopPoll(failed, true);
  assert.equal(settled.apply, true);
});

test("polls lead as usual when no self-origin stop is pending", () => {
  for (const frame of [TERMINAL_OFF, DRAINING]) {
    const settled = remoteAccessSelfStopPoll(frame, false);
    assert.equal(settled.apply, true);
    assert.equal(settled.expectingDisconnect, false);
  }
});

test("a self-origin stop settles on off, not a permanent stopping", () => {
  let shown = TERMINAL_OFF;
  let expecting = true;
  // Polling restarts in perform()'s finally, so the first poll can land in the drain window.
  for (const frame of [DRAINING, DRAINING]) {
    const settled = remoteAccessSelfStopPoll(frame, expecting);
    expecting = settled.expectingDisconnect;
    if (settled.apply) {
      shown = frame;
    }
  }
  assert.equal(shown.state, "off");
  assert.equal(expecting, true);
});

test("every connector error the backend reports gets a next step", () => {
  // Mirrors the allowlist in utils/remote_access_settings.py.
  for (const error of [
    "cloudflared is unavailable",
    "cloudflared did not produce a URL",
    "Cloudflare rate limited the request",
    "Cloudflare URL was not reachable",
    "cloudflared did not register a connection",
    "cloudflared exited",
    "cloudflared could not be stopped",
  ]) {
    const message = remoteAccessErrorMessage(error);
    assert.ok(message && message !== error, error);
  }
  assert.equal(remoteAccessErrorMessage(null), null);
  assert.equal(
    remoteAccessErrorMessage("Cloudflare tunnel failed"),
    "Cloudflare tunnel failed",
  );
});

const REMOTE_SECTION_SOURCE = readSrc(
  "features/settings/components/remote-access-section.tsx",
);

test("the Remote section exposes a Restart action and labels a new URL after it", () => {
  assert.match(REMOTE_SECTION_SOURCE, /restartRemoteAccess/);
  assert.match(
    REMOTE_SECTION_SOURCE,
    /\{busy === "restart" \? "Restarting…" : "Restart"\}/,
  );
  assert.match(REMOTE_SECTION_SOURCE, /New remote URL/);
  const apiSource = readSrc("features/settings/api/remote-access.ts");
  assert.match(apiSource, /requestRemoteAccess\("\/restart"/);
});

test("a Restart from the old remote URL stops polling once the URL moves", () => {
  assert.match(
    REMOTE_SECTION_SOURCE,
    /originRetired = operation === "restart" && next\.url !== status\?\.url;/,
  );
  assert.match(REMOTE_SECTION_SOURCE, /setPollEnabled\(!originRetired\)/);
});

test("a Restart acks only a new, online URL", () => {
  const online = normalizeRemoteAccessStatus(
    apiStatus({ state: "online", url: TUNNEL }),
  );
  const old = "https://old-otter-review.trycloudflare.com";
  assert.equal(remoteAccessRestartAckUrl(old, online), TUNNEL);
  assert.equal(remoteAccessRestartAckUrl(null, online), TUNNEL);
  // the same URL means no handoff retired a connector
  assert.equal(remoteAccessRestartAckUrl(TUNNEL, online), null);
  for (const state of ["starting", "error", "off", "stopping"] as const) {
    assert.equal(
      remoteAccessRestartAckUrl(
        old,
        normalizeRemoteAccessStatus(apiStatus({ state, url: TUNNEL })),
      ),
      null,
    );
  }
  assert.equal(
    remoteAccessRestartAckUrl(
      old,
      normalizeRemoteAccessStatus(apiStatus({ state: "online", url: null })),
    ),
    null,
  );
});

test("a Restart acks the new URL after applying it, without holding the busy state", () => {
  const apiSource = readSrc("features/settings/api/remote-access.ts");
  assert.match(apiSource, /requestRemoteAccess\("\/restart\/ack"/);
  assert.match(apiSource, /JSON\.stringify\(\{ url \}\)/);
  assert.match(
    apiSource,
    /requestRemoteAccess\("\/restart\/ack", \{\s*method: "POST"/,
  );
  // best effort: a failed ack must not surface as a Restart error
  assert.match(apiSource, /\(\) => undefined,\s*\(\) => undefined,/);
  const afterPerform = REMOTE_SECTION_SOURCE.slice(
    REMOTE_SECTION_SOURCE.indexOf("const restart = async"),
  );
  assert.match(
    afterPerform,
    /ack\.url = remoteAccessRestartAckUrl\(previousUrl, next\);/,
  );
  assert.match(
    afterPerform,
    /await perform\([\s\S]*\);\s*\/\/[^\n]*\n\s*if \(ack\.url\) \{\s*void acknowledgeRemoteAccessRestart\(ack\.url\);/,
  );
});

test("the permissions default to off when the server does not report them", () => {
  const s = normalizeRemoteAccessStatus(
    apiStatus({ state: "online", url: TUNNEL }),
  );
  assert.equal(s.allowTools, false);
  assert.equal(s.allowMcp, false);
  assert.equal(s.toolCallsPaused, false);
});
