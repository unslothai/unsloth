// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A Remote Unsloth connection is only "full fidelity" if the composer actually reads what the
// instance said (unslothai/unsloth#20442). These cover the whole read path: the saved type that
// reaches the backend, the per-connection store, and the answers the composer's gates consume.

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const remote = await import("../src/features/chat/remote-unsloth-capabilities.ts");
const providers = await import("../src/features/chat/external-providers.ts");

const DAY = 24 * 60 * 60 * 1000;

function advertised(overrides: Record<string, boolean> = {}) {
  return {
    status: "advertised",
    checked_at: Date.now(),
    capabilities: overrides,
  };
}

function forget(connectionId: string): void {
  remote.setRemoteUnslothCapabilities(connectionId, null);
}

test("a Remote Unsloth connection keeps its own type on the wire", () => {
  // Flattened to "openai" it is a generic server again: no handshake, no Unsloth paths.
  assert.equal(
    providers.toExternalBackendProviderType(remote.REMOTE_UNSLOTH_PROVIDER_TYPE),
    "unsloth_studio",
  );
});

test("nothing is known until an instance answers", () => {
  forget("conn-none");
  assert.equal(remote.remoteUnslothFlag("conn-none", "tools"), null);
  assert.equal(
    remote.remoteUnslothToolsGate("unsloth_studio", "conn-none").allowed,
    null,
  );
  // A connection of another type has no handshake to consult, whatever its id.
  assert.equal(remote.remoteUnslothFlagFor("openai", "conn-none", "tools"), null);
});

test("an advertised answer is honoured per connection, not per provider type", () => {
  const strict = "conn-strict";
  const capable = "conn-capable";
  remote.setRemoteUnslothCapabilities(strict, remote.remoteUnslothRecordFromProbe(advertised({ tools: false })));
  remote.setRemoteUnslothCapabilities(capable, remote.remoteUnslothRecordFromProbe(advertised({ tools: true })));

  assert.equal(remote.remoteUnslothFlag(strict, "tools"), false);
  assert.equal(remote.remoteUnslothFlag(capable, "tools"), true);

  // The registry default for this provider type is "can"; the instance's own no has to win.
  providers.setProviderModelCapabilities("unsloth_studio", { "*": { studio_tools: true } });
  assert.equal(providers.providerModelSupportsStudioTools("unsloth_studio", "any-model", strict), false);
  assert.equal(providers.providerModelSupportsStudioTools("unsloth_studio", "any-model", capable), true);
  // Asked without a connection, it stays the registry default rather than inheriting either answer.
  assert.equal(providers.providerModelSupportsStudioTools("unsloth_studio", "any-model", null), true);

  forget(strict);
  forget(capable);
});

test("a refused control says who refused it and what to do", () => {
  const id = "conn-refused";
  remote.setRemoteUnslothCapabilities(id, remote.remoteUnslothRecordFromProbe(advertised({ tools: false })));

  const gate = remote.remoteUnslothToolsGate("unsloth_studio", id);
  assert.equal(gate.allowed, false);
  assert.match(gate.reason ?? "", /does not run tool calls/);
  // Names who said no; it does not promise a switch here that only the peer's operator has.
  assert.match(gate.reason ?? "", /Unsloth instance/);
  // The same answer drives the send path, so a stale pill cannot smuggle tools through.
  assert.equal(providers.providerModelSupportsStudioTools("unsloth_studio", "m", id), false);

  forget(id);
});

test("vision refusals reach attachments with the instance's own words", () => {
  const id = "conn-no-images";
  remote.setRemoteUnslothCapabilities(id, remote.remoteUnslothRecordFromProbe(advertised({ vision_input: false })));

  assert.equal(providers.providerModelSupportsVision("unsloth_studio", "any-model", id), false);
  const gate = remote.remoteUnslothVisionGate("unsloth_studio", id);
  assert.equal(gate.allowed, false);
  assert.match(gate.reason ?? "", /does not accept image input/);

  forget(id);
});

test("an older peer is unknown, never incapable", () => {
  const id = "conn-old";
  remote.setRemoteUnslothCapabilities(id, remote.remoteUnslothRecordFromProbe({ status: "no_handshake" }));

  assert.equal(remote.remoteUnslothFlag(id, "tools"), null);
  // With nothing advertised, the pre-existing registry default is what a caller falls back on.
  assert.equal(providers.providerModelSupportsStudioTools("unsloth_studio", "m", id), true);
  assert.equal(remote.remoteUnslothHandshakeSeen(id), false);
  assert.deepEqual(remote.remoteUnslothAdvertisedFlags(id), []);

  forget(id);
});

test("an answer expires instead of haunting a rebuilt instance", () => {
  const id = "conn-stale";
  remote.setRemoteUnslothCapabilities(
    id,
    remote.remoteUnslothRecordFromProbe({ ...advertised({ tools: false }), checked_at: (Date.now() - 2 * DAY) / 1000 }),
  );
  assert.equal(remote.remoteUnslothFlag(id, "tools"), null);

  forget(id);
});

test("a probe body that is not one is dropped rather than half-believed", () => {
  assert.equal(remote.remoteUnslothRecordFromProbe({ status: "nonsense" }), null);
  assert.equal(remote.remoteUnslothRecordFromProbe(null), null);

  const id = "conn-junk";
  remote.setRemoteUnslothCapabilities(
    id,
    remote.remoteUnslothRecordFromProbe({
      ...advertised({ tools: true, definitely_not_a_flag: true }),
      unknown_capabilities: ["definitely_not_a_flag"],
    }),
  );
  assert.equal(remote.remoteUnslothFlag(id, "tools"), true);
  // Junk never becomes a control; it stays visible as something this build does not know.
  assert.deepEqual(remote.remoteUnslothAdvertisedFlags(id), ["tools"]);
  assert.deepEqual(remote.remoteUnslothCapabilitiesFor(id)?.unknownCapabilities, [
    "definitely_not_a_flag",
  ]);

  forget(id);
});

test("pruning follows deleted connections", () => {
  const id = "conn-deleted";
  remote.setRemoteUnslothCapabilities(id, remote.remoteUnslothRecordFromProbe(advertised({ tools: true })));
  assert.equal(remote.remoteUnslothFlag(id, "tools"), true);
  // Keeping list includes it, so the answer survives an unrelated deletion.
  remote.pruneRemoteUnslothCapabilities([id, "some-other-connection"]);
  assert.equal(remote.remoteUnslothFlag(id, "tools"), true);
  remote.pruneRemoteUnslothCapabilities([]);
  assert.equal(remote.remoteUnslothFlag(id, "tools"), null);
});

test("the composer asks the instance instead of assuming", () => {
  const composer = readSrc("features/chat/shared-composer.tsx");
  // The handshake is subscribed to, so a control lights up when the answer lands mid-session.
  assert.match(composer, /subscribeRemoteUnslothCapabilities/);
  // Tools and Search both go off on a refusal; a pill that only looks on is the silent degradation.
  assert.match(composer, /const remoteToolsRefused = remoteToolsGate\.allowed === false;/);
  assert.match(composer, /const codeDisabled =\s*remoteToolsRefused \|\|/);
  assert.match(composer, /const searchDisabled =\s*remoteToolsRefused \|\|/);
  // A refused thinking control stays visible and disabled with the reason, rather than vanishing.
  assert.match(composer, /remoteThinkingRefused \? remoteThinkingGate\.reason/);
});

test("MCP is gated on the peer accepting tool calls, not on its own MCP servers", () => {
  const composer = readSrc("features/chat/shared-composer.tsx");
  // Local MCP servers feed the local loop; what the peer must do is accept the resulting calls.
  assert.match(composer, /disabled=\{!supportsTools && remoteToolsGate\.allowed !== true\}/);
  // And only a Remote Unsloth peer opens that path. `remoteToolsGate` answers null for every other
  // provider type, so a vendor advertising Studio tools must not light MCP up (#20442 review F2).
  const mcpItem = composer.slice(composer.indexOf("mcp: ("), composer.indexOf("mcp: (") + 900);
  assert.doesNotMatch(mcpItem, /externalUsesStudioTools/);
});

test("the sync reads a handshake for remote connections and prunes deleted ones", () => {
  const sync = readSrc("features/chat/sync-external-providers.ts");
  assert.match(sync, /void refreshRemoteUnslothCapabilities\(syncedProviders, isCurrent\)/);
  assert.match(sync, /pruneRemoteUnslothCapabilities\(loadedConfigRows\.map\(\(config\) => config\.id\)\)/);
});
test("every vision question names the connection that answers it", async () => {
  // Asking "does this model take images?" without a connection id ignores the peer's own
  // `vision_input` answer, so attachments stayed offered for an instance that refuses them.
  // The argument is optional by design, which makes the omission silent - hence this guard.
  const { readdirSync, readFileSync } = await import("node:fs");
  const { join, basename } = await import("node:path");
  const { fileURLToPath } = await import("node:url");
  const root = fileURLToPath(new URL("../src", import.meta.url));
  const call = "providerModelSupportsVision(";
  const offenders: string[] = [];
  const checkFile = (file: string) => {
    const text = readFileSync(file, "utf8");
    let pos = 0;
    for (;;) {
      const at = text.indexOf(call, pos);
      if (at < 0) return;
      let depth = 0;
      let end = at + call.length - 1;
      for (; end < text.length; end++) {
        if ("([{".includes(text[end])) depth++;
        else if (")]}".includes(text[end]) && --depth === 0) break;
      }
      const args = text.slice(at + call.length, end);
      let nesting = 0;
      let count = args.trim() === "" ? 0 : 1;
      for (const ch of args) {
        if ("([{".includes(ch)) nesting++;
        else if (")]}".includes(ch)) nesting--;
        else if (ch === "," && nesting === 0) count++;
      }
      // Picker row metadata is the one place that asks without a connection: `connectedModelMarks`
      // only receives provider type + slug, so its vision badge can disagree with a peer that
      // refused images. Cosmetic (nothing is sent from here); fix by threading the id through.
      const providerTypeOnly = new Set(["connected-model-meta.ts"]);
      if (count < 3 && !providerTypeOnly.has(basename(file))) {
        offenders.push(`${basename(file)}: ${args.replace(/\s+/g, " ").trim()}`);
      }
      pos = end + 1;
    }
  };
  const walk = (dir: string) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      if (entry.isDirectory()) walk(join(dir, entry.name));
      else if (/\.tsx?$/.test(entry.name)) checkFile(join(dir, entry.name));
    }
  };
  walk(root);
  assert.deepEqual(offenders, []);
});
