// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import * as formatFastApiError from "../src/lib/format-fastapi-error.ts";
import * as routeAbsent from "../src/features/settings/api/settings-route-absent.ts";
import type * as TrustedFoldersApi from "../src/features/settings/api/trusted-tool-folders.ts";

function client(response: () => Response) {
  const requests: { path: string; init?: RequestInit }[] = [];
  const api = loadWithStubs<typeof TrustedFoldersApi>(
    new URL("../src/features/settings/api/trusted-tool-folders.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (path: string, init?: RequestInit) => {
          requests.push({ path, init });
          return response();
        },
      },
      "@/lib/format-fastapi-error": formatFastApiError,
      "./settings-route-absent": routeAbsent,
    },
  );
  return { api, requests };
}

test("one folder per line, blank lines and padding dropped", () => {
  const { api } = client(() => new Response("{}"));
  assert.deepEqual(api.parseTrustedFolders("  /opt/tools \r\n\n C:\\Tools\\bin\n"), [
    "/opt/tools",
    "C:\\Tools\\bin",
  ]);
  assert.deepEqual(api.parseTrustedFolders("\n \n"), []);
});

test("saves the list and returns what the backend stored", async () => {
  const { api, requests } = client(
    () => new Response(JSON.stringify({ folders: ["/real/tools"] }), { status: 200 }),
  );
  assert.deepEqual(await api.updateTrustedToolFolders(["/opt/tools"], "fallback"), ["/real/tools"]);
  assert.equal(requests[0].path, "/api/settings/trusted-tool-folders");
  assert.equal(requests[0].init?.method, "PUT");
  assert.deepEqual(JSON.parse(String(requests[0].init?.body)), { folders: ["/opt/tools"] });
});

test("a refusal surfaces the backend's reason", async () => {
  const { api } = client(
    () =>
      new Response(JSON.stringify({ detail: "Folder 1 is not an absolute path." }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      }),
  );
  await assert.rejects(api.updateTrustedToolFolders(["tools"], "fallback"), /absolute path/);
});

test("an older backend without the route reads as absent", async () => {
  const { api } = client(() => new Response("", { status: 404 }));
  await assert.rejects(api.loadTrustedToolFolders("fallback"), {
    name: "SettingsRouteAbsentError",
  });
});

test("appendTrustedFolder adds new paths once and handles trailing slashes cleanly", () => {
  const { api } = client(() => new Response("{}"));

  assert.deepEqual(api.appendTrustedFolder("", "/Users/you/tools"), {
    draft: "/Users/you/tools",
    folders: ["/Users/you/tools"],
    added: true,
  });

  assert.deepEqual(
    api.appendTrustedFolder("  /Users/you/tools \n\n", "/opt/scripts"),
    {
      draft: "/Users/you/tools\n/opt/scripts",
      folders: ["/Users/you/tools", "/opt/scripts"],
      added: true,
    },
  );

  // Deduplicates exact and trailing-slash variants on POSIX and Windows.
  assert.deepEqual(api.appendTrustedFolder("/Users/you/tools/", "/Users/you/tools"), {
    draft: "/Users/you/tools/",
    folders: ["/Users/you/tools/"],
    added: false,
  });
  assert.deepEqual(api.appendTrustedFolder("C:\\Tools", "C:/Tools\\"), {
    draft: "C:\\Tools",
    folders: ["C:\\Tools"],
    added: false,
  });

  // Ignores blank picks and preserves root / literal POSIX backslash paths.
  assert.deepEqual(api.appendTrustedFolder("/opt/tools", "   "), {
    draft: "/opt/tools",
    folders: ["/opt/tools"],
    added: false,
  });
  assert.deepEqual(api.appendTrustedFolder("/", "/"), {
    draft: "/",
    folders: ["/"],
    added: false,
  });
  assert.deepEqual(api.appendTrustedFolder("C:\\", "C:/"), {
    draft: "C:\\",
    folders: ["C:\\"],
    added: false,
  });
  assert.deepEqual(api.appendTrustedFolder("/tmp/dir\\", "/tmp/dir"), {
    draft: "/tmp/dir\\\n/tmp/dir",
    folders: ["/tmp/dir\\", "/tmp/dir"],
    added: true,
  });

  // Accepts paths with internal spaces.
  assert.deepEqual(api.appendTrustedFolder("", "/Users/you/my tools"), {
    draft: "/Users/you/my tools",
    folders: ["/Users/you/my tools"],
    added: true,
  });

  // Rejects line breaks and leading/trailing spaces so picker paths cannot split or truncate on save.
  assert.deepEqual(api.appendTrustedFolder("/opt/tools", "/home/me/picked\n~/tools"), {
    draft: "/opt/tools",
    folders: ["/opt/tools"],
    added: false,
    rejected: true,
  });
  assert.deepEqual(api.appendTrustedFolder("/opt/tools", "/home/me/picked\r~/tools"), {
    draft: "/opt/tools",
    folders: ["/opt/tools"],
    added: false,
    rejected: true,
  });
  assert.deepEqual(api.appendTrustedFolder("/opt/tools", "/home/me/picked\n"), {
    draft: "/opt/tools",
    folders: ["/opt/tools"],
    added: false,
    rejected: true,
  });
  assert.deepEqual(api.appendTrustedFolder("/opt/tools", "/home/me/tools "), {
    draft: "/opt/tools",
    folders: ["/opt/tools"],
    added: false,
    rejected: true,
  });
  assert.deepEqual(api.appendTrustedFolder("/opt/tools", " /home/me/tools"), {
    draft: "/opt/tools",
    folders: ["/opt/tools"],
    added: false,
    rejected: true,
  });
  // Also rejects characters stripped by Python str.strip() (U+001C..U+001F, U+0085) and JS trim (U+FEFF).
  for (const ch of ["\u001c", "\u001d", "\u001e", "\u001f", "\u0085", "\ufeff"]) {
    assert.deepEqual(api.appendTrustedFolder("/opt/tools", `/home/me/tools${ch}`), {
      draft: "/opt/tools",
      folders: ["/opt/tools"],
      added: false,
      rejected: true,
    });
    assert.deepEqual(api.appendTrustedFolder("/opt/tools", `${ch}/home/me/tools`), {
      draft: "/opt/tools",
      folders: ["/opt/tools"],
      added: false,
      rejected: true,
    });
  }
});

test("Save stays disabled until the stored list has loaded", () => {
  const tab = readFileSync(
    new URL("../src/features/settings/tabs/sandbox-tab.tsx", import.meta.url),
    "utf8",
  );
  const section = tab.slice(tab.indexOf("function TrustedFoldersSection()"));
  // A failed load leaves `saved` null; an enabled Save would send [] over the stored folders.
  assert.match(section, /const unsaveable =\s*saved === null \|\|/);
  assert.match(section, /disabled=\{saving \|\| unsaveable\}/);
  assert.match(section, /disabled=\{saving \|\| saved === null\}/);
});

test("TrustedFoldersSection renders a full-width fixed-size editor and folder browser", () => {
  const tab = readFileSync(
    new URL("../src/features/settings/tabs/sandbox-tab.tsx", import.meta.url),
    "utf8",
  );
  const section = tab.slice(tab.indexOf("function TrustedFoldersSection()"));
  assert.match(section, /<Textarea[\s\S]*fieldSizing="fixed"/);
  assert.match(section, /font-mono text-xs md:text-xs/);
  assert.match(section, /<FolderBrowser[\s\S]*showModelHints=\{false\}/);
  assert.match(section, /<FolderBrowser[\s\S]*acceptUnbrowsable=\{true\}/);
  assert.match(section, /if \(result\.rejected\)/);
});
