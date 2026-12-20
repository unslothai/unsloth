// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { beforeEach, test } from "node:test";

import {
  CONNECTION_PROFILES_STORAGE_KEY,
  type ConnectionProfile,
  loadConnectionProfiles,
  saveConnectionProfiles,
  selectConnectionProfile,
} from "../src/features/auth/connection-profiles.ts";
import {
  apiUrl,
  getApiTarget,
  getApiTargetGeneration,
  resetApiBase,
  setApiBase,
} from "../src/lib/api-base.ts";
import {
  isLoopbackHubUrl,
  needsTrustedTransportWarning,
  normalizeHubUrl,
  setRemoteApiBase,
} from "../src/lib/api-target.ts";

let values: Map<string, string>;

beforeEach(() => {
  values = new Map<string, string>();
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (key: string) => values.get(key) ?? null,
      setItem: (key: string, value: string) => values.set(key, String(value)),
      removeItem: (key: string) => values.delete(key),
    },
  });
  resetApiBase();
});

test("hub URLs accept HTTPS and user-managed Tailscale HTTP without trailing slashes", () => {
  assert.equal(
    normalizeHubUrl("  HTTPS://Studio.Example.com///  "),
    "https://studio.example.com",
  );
  assert.equal(
    normalizeHubUrl("http://studio.tail1234.ts.net:8000/"),
    "http://studio.tail1234.ts.net:8000",
  );
  assert.equal(
    normalizeHubUrl("http://100.100.23.23:8000/studio///"),
    "http://100.100.23.23:8000/studio",
  );
});

test("hub URLs reject credentials, non-HTTP schemes, malformed hosts, queries, and fragments", () => {
  for (const input of [
    "",
    "https://",
    "https://user:password@studio.example.com",
    "https://user@studio.example.com",
    "ftp://studio.example.com",
    "file:///tmp/studio",
    "not a URL",
    "https://studio.example.com:invalid",
    "https://studio.example.com/?token=secret",
    "https://studio.example.com/#refresh-secret",
    "https://studio.example.com?",
    "https://studio.example.com#",
  ]) {
    assert.throws(() => normalizeHubUrl(input), Error, input);
  }
});

test("profile IDs survive normalized save/load round trips in a versioned record", () => {
  const profile: ConnectionProfile = {
    id: "office-hub",
    name: "Office hub",
    hubUrl: "https://studio.example.com/",
  };
  saveConnectionProfiles([profile]);
  const first = loadConnectionProfiles();
  assert.deepEqual(first.profiles, [
    {
      id: "office-hub",
      name: "Office hub",
      hubUrl: "https://studio.example.com",
    },
  ]);
  saveConnectionProfiles(first.profiles);
  assert.equal(loadConnectionProfiles().profiles[0]?.id, "office-hub");
  const persisted = JSON.parse(
    values.get(CONNECTION_PROFILES_STORAGE_KEY) ?? "null",
  );
  assert.equal(persisted.version, 1);
});

test("profile persistence stores only the public profile fields, never a password", () => {
  const withPassword = {
    id: "office-hub",
    name: "Office hub",
    hubUrl: "https://studio.example.com",
    password: "never-persist-this",
  };
  saveConnectionProfiles([withPassword]);
  const raw = values.get(CONNECTION_PROFILES_STORAGE_KEY) ?? "";
  assert.equal(raw.includes("never-persist-this"), false);
  assert.deepEqual(
    Object.keys(loadConnectionProfiles().profiles[0] ?? {}).sort(),
    ["hubUrl", "id", "name"],
  );
});

test("profile selection defaults to local and persists an explicit remote or local choice", () => {
  assert.deepEqual(loadConnectionProfiles(), {
    profiles: [],
    selectedProfileId: null,
  });
  saveConnectionProfiles([
    {
      id: "office-hub",
      name: "Office hub",
      hubUrl: "https://studio.example.com",
    },
  ]);
  selectConnectionProfile("office-hub");
  assert.equal(loadConnectionProfiles().selectedProfileId, "office-hub");
  selectConnectionProfile(null);
  assert.equal(loadConnectionProfiles().selectedProfileId, null);
});

test("API targets start local, expose a normalized remote base, join paths, and restore local routing", () => {
  assert.deepEqual(getApiTarget(), { kind: "local", port: 0 });
  setApiBase(8888);
  assert.deepEqual(getApiTarget(), { kind: "local", port: 8888 });
  assert.equal(apiUrl("/api/health"), "http://127.0.0.1:8888/api/health");

  setRemoteApiBase("office-hub", "https://studio.example.com/");
  assert.deepEqual(getApiTarget(), {
    kind: "remote",
    profileId: "office-hub",
    baseUrl: "https://studio.example.com",
  });
  assert.equal(apiUrl("/api/health"), "https://studio.example.com/api/health");

  setApiBase(9999);
  assert.equal(apiUrl("/v1/models"), "http://127.0.0.1:9999/v1/models");
  const generation = getApiTargetGeneration();
  setApiBase(9999);
  assert.equal(getApiTargetGeneration(), generation, "a repeated port event tripped target fences");
});

test("only non-loopback plain HTTP hubs require a trusted-transport warning", () => {
  for (const hubUrl of [
    "http://localhost:8888",
    "http://127.0.0.1:8888",
    "http://[::1]:8888",
  ]) {
    assert.equal(isLoopbackHubUrl(hubUrl), true, hubUrl);
    assert.equal(needsTrustedTransportWarning(hubUrl), false, hubUrl);
  }
  assert.equal(isLoopbackHubUrl("https://studio.tail1234.ts.net"), false);
  assert.equal(
    needsTrustedTransportWarning("https://studio.tail1234.ts.net"),
    false,
  );
  for (const hubUrl of [
    "http://studio.tail1234.ts.net:8000",
    "http://100.100.23.23:8000/studio",
    "http://192.168.1.10:8888",
  ]) {
    assert.equal(isLoopbackHubUrl(hubUrl), false, hubUrl);
    assert.equal(needsTrustedTransportWarning(hubUrl), true, hubUrl);
  }
});

test("the bundle copyright is the original sentence, not a modification note", () => {
  const config = JSON.parse(
    readFileSync(
      new URL("../../src-tauri/tauri.conf.json", import.meta.url),
      "utf8",
    ),
  );
  assert.equal(config.bundle.copyright, "© 2026 Unsloth AI. All rights reserved.");
});

test("desktop CSP adds only sanitized explicit hub origins to connect-src and leaves default-src self-only", () => {
  const configUrl = new URL("../../src-tauri/tauri.conf.json", import.meta.url);
  const mainUrl = new URL("../../src-tauri/src/main.rs", import.meta.url);
  const config = JSON.parse(readFileSync(configUrl, "utf8"));
  const csp = config.app.security.csp as string;
  const directives = new Map(
    csp.split(";").map((directive) => {
      const [name, ...sources] = directive.trim().split(/\s+/);
      return [name, sources.join(" ")];
    }),
  );
  assert.equal(directives.get("default-src"), "'self'");
  const connectSources = (directives.get("connect-src") ?? "").split(/\s+/);
  assert.equal(
    connectSources.some(
      (source) => source === "http:" || source === "https:" || source === "*",
    ),
    false,
  );

  const main = readFileSync(mainUrl, "utf8");
  assert.match(main, /UNSLOTH_STUDIO_HUB_URLS/);
  const extensionAt = main.indexOf("fn extend_csp_with_hub_endpoints");
  assert.notEqual(extensionAt, -1);
  const extension = main.slice(
    extensionAt,
    main.indexOf("\nfn main()", extensionAt),
  );
  assert.match(extension, /configured_hub_endpoints/);
  assert.match(extension, /append_connect_sources/);
  assert.doesNotMatch(
    extension,
    /default-src|img-src|media-src|append_sources_to/,
  );
  assert.match(main, /fn configured_hub_endpoints[\s\S]*?csp_sources_from\(/);
});
