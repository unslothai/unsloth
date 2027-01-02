// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  argumentsAreBlank,
  createMcpStdioSnapshot,
  looksLikeCommandLine,
  resolveMcpStdioUrl,
} from "../src/features/chat/mcp-server-form.ts";
import {
  normalizeMcpUrl,
  UNSLOTH_STUDIO_TOOLS_MCP_URL,
} from "../src/features/chat/mcp-server-url.ts";
import {
  readAfterPendingMcpServerMutations,
  readMcpServerMutationSnapshot,
  subscribeToMcpServerMutationSettlements,
  trackMcpServerMutation,
  waitForPendingMcpServerMutations,
} from "../src/features/chat/api/mcp-server-mutation-tracker.ts";

import { readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

const MCP_SERVERS_API = readSrc("features/chat/api/mcp-servers-api.ts");
const SERVER_FORM = readSrc("features/connectors/server-form.tsx");
const MCP_COMPOSER_BUTTON = readSrc("features/chat/mcp-composer-button.tsx");
const SYSTEMONE_API = readSrc("features/settings/api/systemone.ts");
const TOOL_PROFILE_DIALOG = readSrc(
  "features/recipe-studio/dialogs/tool-profile/tool-profile-dialog.tsx",
);

function deferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

function sourceBetween(source: string, start: string, end: string): string {
  const startIndex = source.indexOf(start);
  const endIndex = source.indexOf(end, startIndex + start.length);
  assert.notEqual(startIndex, -1, `missing source marker: ${start}`);
  assert.notEqual(endIndex, -1, `missing source marker: ${end}`);
  return source.slice(startIndex, endIndex);
}

function typescriptFilesUnder(directory: string): string[] {
  const files: string[] = [];
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) {
      files.push(...typescriptFilesUnder(path));
    } else if (/\.[cm]?tsx?$/.test(entry.name)) {
      files.push(path);
    }
  }
  return files;
}

test("an unchanged stdio form reuses the exact original URL", () => {
  const originalUrl = `python  -m mod --name "a b" ''`;
  const snapshot = createMcpStdioSnapshot(originalUrl, "python", [
    "-m",
    "mod",
    "--name",
    "a b",
    "",
  ]);

  assert.deepEqual(
    resolveMcpStdioUrl("python", ["-m", "mod", "--name", "a b", ""], snapshot),
    { kind: "reuse", url: originalUrl },
  );
});

test("missing legacy arguments default to an empty ordered list", () => {
  const snapshot = createMcpStdioSnapshot("python", "python");
  assert.deepEqual(snapshot.arguments, []);
  assert.deepEqual(resolveMcpStdioUrl("python", [], snapshot), {
    kind: "reuse",
    url: "python",
  });
});

test("command, order, value, and intentional empty argument changes require encoding", () => {
  const snapshot = createMcpStdioSnapshot("python -m mod", "python", [
    "-m",
    "mod",
  ]);

  for (const [command, arguments_] of [
    ["python3", ["-m", "mod"]],
    ["python", ["mod", "-m"]],
    ["python", ["-m", "other"]],
    ["python", ["-m", "mod", ""]],
  ] as const) {
    assert.deepEqual(resolveMcpStdioUrl(command, arguments_, snapshot), {
      kind: "encode",
      command,
      arguments: [...arguments_],
    });
  }
});

/** What the form's own save() sends for a saved server. */
async function savedEdit(wasOn: boolean, useOauth: boolean): Promise<Record<string, unknown>> {
  const save = ts.transpileModule(
    sourceBetween(SERVER_FORM, "  async function save(", "\n  return (\n"),
    { compilerOptions: { target: ts.ScriptTarget.ES2022 } },
  ).outputText;
  const url = "https://app.example/mcp";
  let sent: Record<string, unknown> = {};
  const ignore = () => undefined;
  const scope: Record<string, unknown> = {
    server: { id: "app", url, use_oauth: wasOn },
    address: url, name: "New name", useOauth,
    pairs: [], folder: "", images: [], local: false, edited: false,
    clientId: "", clientSecret: "", callbackHost: "127.0.0.1",
    updateMcpServer: async (_id: string, edit: Record<string, unknown>) => { sent = edit; },
    changedImageMappings: ignore, onSaved: ignore, setSaving: ignore, setError: ignore,
    errorText: String, closed: { current: false },
  };
  await new Function(...Object.keys(scope), `${save}\nreturn save(false);`)(...Object.values(scope));
  return sent;
}

test("a saved server is only taken off sign-in when the form showed it on", async () => {
  // Off in the form because the page is older than the server's switch to sign-in.
  const renamed = await savedEdit(false, false);
  assert.equal(renamed.displayName, "New name");
  assert.equal("useOauth" in renamed, false);
  assert.equal((await savedEdit(true, false)).useOauth, false);
  assert.equal((await savedEdit(true, true)).useOauth, true);
  assert.equal((await savedEdit(false, true)).useOauth, true);
});

test("the helper never parses, splits, joins, trims, or quotes commands", () => {
  const helper = readSrc("features/chat/mcp-server-form.ts");
  assert.doesNotMatch(helper, /\.(?:split|join|trim)\s*\(/);
  assert.doesNotMatch(helper, /JSON\.stringify|replace\s*\(/);
});

test("a pasted command line is offered a split, a single executable is not", () => {
  for (const line of [
    "npx -y @modelcontextprotocol/server-everything",
    "uvx mcp-server-time",
    "python\t-m mod",
    "C:\\Program Files\\nodejs\\node.exe",
  ]) {
    assert.equal(looksLikeCommandLine(line), true, line);
  }
  for (const executable of ["", "npx", " npx ", "uvx\n", "/usr/local/bin/uvx"]) {
    assert.equal(looksLikeCommandLine(executable), false, executable);
  }
});

test("a command line is only split by the backend after the offer is clicked", () => {
  assert.match(
    TOOL_PROFILE_DIALOG,
    /looksLikeCommandLine\(provider\.command \?\? ""\) &&[\s\S]*?onClick=\{\(\) => onSplitProviderCommand\(provider\)\}[\s\S]*?Split into arguments/,
  );
  assert.match(
    TOOL_PROFILE_DIALOG,
    /async function splitProviderCommand[\s\S]*await decodeMcpStdioCommand\(command\)/,
  );
});

test("a recipe split never overwrites arguments typed while it was pending", () => {
  assert.equal(argumentsAreBlank(undefined), true);
  assert.equal(argumentsAreBlank(["", "  "]), true);
  assert.equal(argumentsAreBlank(["", "--local-timezone=UTC"]), false);
  const split = sourceBetween(
    TOOL_PROFILE_DIALOG,
    "async function splitProviderCommand",
    "function addProviderArg",
  );
  assert.match(
    split,
    /await decodeMcpStdioCommand\(command\);[\s\S]*providersRef\.current\.map\(\(provider\) =>\s*provider\.id === target\.id &&\s*provider\.command === command &&\s*argumentsAreBlank\(provider\.args\)\s*\?/,
  );
});

test("servers added or switched on from a chat join that chat's apps", () => {
  assert.match(MCP_COMPOSER_BUTTON, /openAppsPage\(serverId \? \{ serverId, signIn, chatEpoch \} : \{ add: true, chatEpoch \}\)/);
  assert.match(MCP_COMPOSER_BUTTON, /openAppsPage\(\{ entryId, chatEpoch \}\)/);
  const page = readSrc("features/connectors/connectors-page.tsx");
  assert.equal(page.match(/void addMcpServersToChat\(\[[a-z_.]+\], chatEpoch\)/g)?.length, 9);
  assert.doesNotMatch(readSrc("components/assistant-ui/tool-fallback.tsx"), /chatEpoch/);
});

test("composer applies new presets and keeps existing app choices local to the chat", () => {
  assert.doesNotMatch(MCP_COMPOSER_BUTTON, /updateMcpServer\(/);
  assert.match(
    MCP_COMPOSER_BUTTON,
    /const applyServer = useCallback[\s\S]*setServers\(\(current\)[\s\S]*candidate\.id === server\.id/,
  );
  assert.match(
    MCP_COMPOSER_BUTTON,
    /target = await createMcpServer\([\s\S]*applyServer\(target\)[\s\S]*pendingUrlsRef\.current\.delete\(norm\)/,
  );
  assert.match(
    MCP_COMPOSER_BUTTON,
    /store\.includeMcpServer\(target\.id\)[\s\S]*store\.selectMcpServers\(ids\.filter[\s\S]*pendingUrlsRef\.current\.delete\(norm\)/,
  );
  assert.match(
    MCP_COMPOSER_BUTTON,
    /const \[serversLoaded, setServersLoaded\] = useState\(false\)[\s\S]*const hasLoadedServerSnapshotRef = useRef\(false\);[\s\S]*setServersLoaded\(false\);[\s\S]*setServers\(rows\);\s*hasLoadedServerSnapshotRef\.current = true;\s*setServersLoaded\(true\)/,
  );
  assert.match(
    MCP_COMPOSER_BUTTON,
    /catch \{\s*if \(\s*listRefreshGenerationRef\.current === generation &&\s*hasLoadedServerSnapshotRef\.current\s*\) \{\s*setProjectIds\(\[\]\);\s*setCheckingAuth\(false\);\s*setServersLoaded\(true\);/,
  );
  assert.match(
    MCP_COMPOSER_BUTTON,
    /disabled=\{excluded \|\| waiting \|\| !serversLoaded \|\| pendingUrls\.has\(normalizeMcpUrl\(opts\.url\)\)\}/,
  );
});

test("MCP configuration remains reachable when the loaded model lacks tools", () => {
  assert.doesNotMatch(MCP_COMPOSER_BUTTON, /aria-disabled=\{true\}/);
  assert.match(MCP_COMPOSER_BUTTON, /The loaded model cannot use MCP tools/);
  assert.doesNotMatch(MCP_COMPOSER_BUTTON, /disabled=\{[^}]*!usable/);
  assert.match(
    MCP_COMPOSER_BUTTON,
    /<DropdownMenuItem\s+onSelect=\{\(\) => \{\s*closeRef\.current\(\);\s*openAppsPage\(\{ tab: "apps", chatEpoch \}\);/,
  );
});

test("open-time reconciliation waits for every mutation across component lifetimes", async () => {
  const first = deferred<void>();
  const second = deferred<void>();
  const batchNotified = deferred<void>();
  let notificationCount = 0;
  const unsubscribe = subscribeToMcpServerMutationSettlements(() => {
    notificationCount += 1;
    batchNotified.resolve();
  });
  trackMcpServerMutation(first.promise);

  let reconciled = false;
  const reconciliation = waitForPendingMcpServerMutations().then(() => {
    reconciled = true;
  });
  await Promise.resolve();
  assert.equal(
    reconciled,
    false,
    "the first pending mutation must hold refresh",
  );

  trackMcpServerMutation(second.promise);
  first.resolve();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(
    reconciled,
    false,
    "a mutation added during settlement must also hold refresh",
  );

  second.resolve();
  await reconciliation;
  await batchNotified.promise;
  unsubscribe();
  assert.equal(reconciled, true);
  assert.equal(
    notificationCount,
    2,
    "each settled mutation publishes its epoch",
  );
});

test("a settled successor can reconcile while an older mutation remains pending", async () => {
  const first = deferred<void>();
  const second = deferred<void>();
  let authoritativeRows = ["old"];
  const snapshots: string[][] = [];
  const successorVisible = deferred<void>();
  const predecessorVisible = deferred<void>();

  const unsubscribe = subscribeToMcpServerMutationSettlements(() => {
    void readMcpServerMutationSnapshot(async () => [...authoritativeRows]).then(
      (rows) => {
        snapshots.push(rows);
        if (rows.includes("successor")) successorVisible.resolve();
        if (rows.includes("predecessor")) predecessorVisible.resolve();
      },
    );
  });

  trackMcpServerMutation(first.promise);
  trackMcpServerMutation(second.promise);
  authoritativeRows = ["old", "successor"];
  second.resolve();
  await successorVisible.promise;
  assert.deepEqual(snapshots.at(-1), ["old", "successor"]);

  authoritativeRows = ["old", "successor", "predecessor"];
  first.resolve();
  await predecessorVisible.promise;
  await waitForPendingMcpServerMutations();
  unsubscribe();
  assert.deepEqual(snapshots.at(-1), ["old", "successor", "predecessor"]);
});

test("failed mutations settle waiters without leaking a tracker rejection", async () => {
  const mutation = deferred<void>();
  const tracked = trackMcpServerMutation(mutation.promise);
  assert.equal(tracked, mutation.promise);
  const expectedFailure = assert.rejects(tracked, /save failed/);
  const reconciliation = waitForPendingMcpServerMutations();

  mutation.reject(new Error("save failed"));
  await expectedFailure;
  await reconciliation;
  await waitForPendingMcpServerMutations();
});

test("settlement refreshes a mounted background consumer after another consumer mutates", async () => {
  let authoritativeRows = ["old"];
  let backgroundRows = await readAfterPendingMcpServerMutations(async () => [
    ...authoritativeRows,
  ]);
  let foregroundRows = [...backgroundRows];
  const backgroundUpdated = deferred<void>();
  let notificationCount = 0;
  let notifiedEpoch = 0;

  const unsubscribe = subscribeToMcpServerMutationSettlements((epoch) => {
    notificationCount += 1;
    notifiedEpoch = epoch;
    void readAfterPendingMcpServerMutations(async () => [
      ...authoritativeRows,
    ]).then((rows) => {
      backgroundRows = rows;
      backgroundUpdated.resolve();
    });
  });

  const mutation = deferred<string>();
  const tracked = trackMcpServerMutation(mutation.promise);
  assert.equal(tracked, mutation.promise);
  authoritativeRows = ["new"];
  mutation.resolve("saved");

  assert.equal(await tracked, "saved");
  foregroundRows = await readAfterPendingMcpServerMutations(async () => [
    ...authoritativeRows,
  ]);
  await backgroundUpdated.promise;
  unsubscribe();

  assert.deepEqual(foregroundRows, ["new"]);
  assert.deepEqual(backgroundRows, ["new"]);
  assert.equal(notificationCount, 1);
  assert.ok(
    notifiedEpoch >= 2,
    "registration and settlement both advance epoch",
  );
});

test("a list read retries when a mutation starts after its pre-read drain", async () => {
  let authoritativeRows = ["old"];
  let readCount = 0;
  const firstReadStarted = deferred<void>();
  const firstReadResult = deferred<string[]>();

  const stableRead = readAfterPendingMcpServerMutations(async () => {
    readCount += 1;
    if (readCount === 1) {
      firstReadStarted.resolve();
      return firstReadResult.promise;
    }
    return [...authoritativeRows];
  });

  await firstReadStarted.promise;
  const mutation = deferred<void>();
  const tracked = trackMcpServerMutation(mutation.promise);
  firstReadResult.resolve(["old"]);
  authoritativeRows = ["new"];
  mutation.resolve();

  await tracked;
  assert.deepEqual(await stableRead, ["new"]);
  assert.equal(readCount, 2, "the overlapping old read must be retried once");
});

test("a rejected overlapping list read retries after settlement subscribers join it", async () => {
  let authoritativeRows = ["old"];
  let readCount = 0;
  let listRequest: Promise<string[]> | null = null;
  const firstReadStarted = deferred<void>();
  const firstReadResult = deferred<string[]>();

  function listRows(): Promise<string[]> {
    if (listRequest) return listRequest;
    const request = readAfterPendingMcpServerMutations(async () => {
      readCount += 1;
      if (readCount === 1) {
        firstReadStarted.resolve();
        return firstReadResult.promise;
      }
      return [...authoritativeRows];
    });
    listRequest = request;
    void request.then(
      () => {
        if (listRequest === request) listRequest = null;
      },
      () => {
        if (listRequest === request) listRequest = null;
      },
    );
    return request;
  }

  const originalRequest = listRows();
  await firstReadStarted.promise;

  const subscriberJoined = deferred<void>();
  let subscriberRequest: Promise<string[]> | null = null;
  let notificationCount = 0;
  const unsubscribe = subscribeToMcpServerMutationSettlements(() => {
    notificationCount += 1;
    subscriberRequest = listRows();
    subscriberJoined.resolve();
  });

  const mutation = deferred<void>();
  const tracked = trackMcpServerMutation(mutation.promise);
  authoritativeRows = ["new"];
  mutation.resolve();
  await tracked;
  await subscriberJoined.promise;

  assert.equal(
    subscriberRequest,
    originalRequest,
    "the settlement subscriber must initially join the in-flight GET",
  );
  firstReadResult.reject(new Error("transient list failure"));

  assert.deepEqual(await originalRequest, ["new"]);
  assert.deepEqual(await subscriberRequest, ["new"]);
  unsubscribe();
  assert.equal(notificationCount, 1);
  assert.equal(readCount, 2, "the failed overlapping GET gets one fresh retry");
});

test("a list rejection without an epoch change preserves the original error", async () => {
  const expected = new Error("unrelated list failure");
  let readCount = 0;
  await assert.rejects(
    readAfterPendingMcpServerMutations(async () => {
      readCount += 1;
      throw expected;
    }),
    (error) => error === expected,
  );
  assert.equal(readCount, 1, "an unrelated failure must not be retried");
});

test("every list consumer uses the shared pending-mutation read barrier", () => {
  const chatRoot = fileURLToPath(
    new URL("../src/features/chat/", import.meta.url),
  );
  const listApi = sourceBetween(
    MCP_SERVERS_API,
    "export function listMcpServers",
    "export function createMcpServer",
  );
  const composerRefresh = sourceBetween(
    MCP_COMPOSER_BUTTON,
    "const refresh = useCallback",
    "if (!watch || settingsOpen) return;",
  );

  const listOccurrences = typescriptFilesUnder(chatRoot)
    .flatMap((file) => {
      const count =
        readFileSync(file, "utf8").match(/\blistMcpServers\s*\(/g)?.length ?? 0;
      return Array.from({ length: count }, () =>
        relative(chatRoot, file).replaceAll("\\", "/"),
      );
    })
    .sort();

  assert.deepEqual(listOccurrences, [
    "api/chat-adapter.ts",
    "api/mcp-servers-api.ts",
    "components/project-mcp-section.tsx",
    "mcp-chat-selection.ts",
    "mcp-chat-selection.ts",
    "mcp-tool-permission.ts",
    "runtime-provider.tsx",
  ]);

  assert.equal(
    MCP_SERVERS_API.match(/return trackMcpServerMutation\(/g)?.length,
    5,
    "create, update, delete, and managed Blender and editor updates must register at the API boundary",
  );
  assert.match(
    listApi,
    /readAfterPendingMcpServerMutations\(\(\) =>[\s\S]*mcpRequest<McpServerConfig\[\]>\("\/"\)/,
    "the shared query boundary must retry reads that overlap tracked mutations",
  );
  assert.match(
    listApi,
    /readMcpServerMutationSnapshot\(\(\) =>[\s\S]*mcpRequest<McpServerConfig\[\]>\("\/"\)/,
    "settlement refreshes must not wait on unrelated older mutations",
  );
  assert.match(
    listApi,
    /minimumMutationEpoch \?\? getMcpServerMutationEpoch\(\)[\s\S]*mcpServerSettlementListRequest\.minimumEpoch >= requestedEpoch/,
    "a newer settlement must replace a snapshot cached for an older epoch",
  );
  assert.match(
    listApi,
    /const slot = \{ minimumEpoch: requestedEpoch, promise: request \}[\s\S]*mcpServerSettlementListRequest === slot/,
    "an older completion must not clear the successor epoch slot",
  );
  assert.match(
    listApi,
    /if \(mcpServerListRequest\) return mcpServerListRequest/,
  );
  assert.match(
    composerRefresh,
    /await listChatMcpServers\(\s*threadId, projectId, waitForPendingMutations, minimumMutationEpoch,/,
  );
  assert.match(
    readSrc("features/chat/mcp-chat-selection.ts"),
    /listMcpServers\(\{ waitForPendingMutations, minimumMutationEpoch \}\)/,
  );
  // Project edits need a settled list so a just-disabled server is never preselected.
  assert.match(
    readFileSync(join(chatRoot, "components/project-mcp-section.tsx"), "utf8"),
    /\blistMcpServers\(\)/,
  );
  assert.match(
    MCP_COMPOSER_BUTTON,
    /subscribeToMcpServerMutationSettlements\(\(epoch\) => \{\s*void refresh\(false, epoch\)/,
  );
  assert.match(
    composerRefresh,
    /listRefreshGenerationRef\.current !== generation/,
  );
  assert.doesNotMatch(MCP_COMPOSER_BUTTON, /waitForPendingMcpServerMutations/);
  assert.doesNotMatch(MCP_COMPOSER_BUTTON, /await refresh\(\)/);
});

test("the Decisions preset matches a row saved under another port", () => {
  for (const url of [
    "http://127.0.0.1:8888/mcp/decisions",
    "http://127.0.0.1:8889/mcp/decisions",
    "http://localhost:8888/mcp/decisions",
    "http://[::1]:8888/mcp/decisions",
    "http://[0:0:0:0:0:0:0:1]:8888/mcp/decisions",
    "http://[::1%25lo0]:8888/mcp/decisions",
    "http://[::ffff:127.0.0.1]:8888/mcp/decisions",
    "http://[::1]:8888/mcp/decisions/?scope=chat",
    "HTTP://LOCALHOST:8888/mcp/decisions",
    "http://user@127.0.0.1:8888/mcp/decisions",
    "http://user:pass@[::1]:8888/mcp/decisions",
    "http://127.0.0.1:/mcp/decisions",
    "http://127.0.0.1:99999/mcp/decisions",
    "http://127.0.0.1:abc/mcp/decisions",
    "http://127.0.0.1\n:8888/mcp/decisions",
  ]) {
    assert.equal(normalizeMcpUrl(url), "studio:decisions", url);
  }
  for (const url of [
    "https://127.0.0.1:8888/mcp/decisions",
    "http://example.com/mcp/decisions",
    "http://128.0.0.1:8888/mcp/decisions",
    "http://127.0.0.01:8888/mcp/decisions",
    "http://[::2]:8888/mcp/decisions",
    "http://127.0.0.1:8888/MCP/DECISIONS",
    "http://127.0.0.1:8888/mcp",
    "http://127.0.0.1:8888/mcp/decisions/extra",
    "http://127.0.0.1:8888/mcp/x/../decisions",
    "http://127.0.0.1:8888/mcp/./decisions",
  ]) {
    assert.notEqual(normalizeMcpUrl(url), "studio:decisions", url);
  }
});

test("the Decisions row stays hidden while the Decision API is off", () => {
  assert.match(
    MCP_COMPOSER_BUTTON,
    /const customServers = servers\.filter\([\s\S]*normalizeMcpUrl\(s\.url\) !== "studio:decisions"/,
  );
  assert.match(
    MCP_COMPOSER_BUTTON,
    /const enabledServers = servers\.filter\([\s\S]*decisionsUrl !== null \|\| normalizeMcpUrl\(s\.url\) !== "studio:decisions"[\s\S]*const enabledCount = enabledServers\.length;/,
  );
});

test("Unsloth Studio is the first preset, any loopback port, and never a custom row", () => {
  const url = "http://127.0.0.1/mcp/studio-tools";
  assert.equal(UNSLOTH_STUDIO_TOOLS_MCP_URL, url);
  const urls = [
    url,
    "http://localhost:8889/mcp/studio-tools/",
    "http://[::1]:8888/mcp/studio-tools",
    url.replace("http", "https"),
    url.replace("127.0.0.1", "example.com"),
    `${url}/extra`,
  ];
  const studio = urls.map((u) => normalizeMcpUrl(u) === "studio:tools");
  assert.deepEqual(studio, [true, true, true, false, false, false]);
  assert.match(
    readSrc("features/chat/mcp-presets.ts"),
    /MCP_PRESETS: readonly McpPreset\[\] = \[\s*\{\s*id: "unsloth-studio",\s*displayName: "Unsloth",\s*url: UNSLOTH_STUDIO_TOOLS_MCP_URL,/,
  );
  assert.match(MCP_COMPOSER_BUTTON, /const customServers = servers\.filter\([^;]*normalizeMcpUrl\(s\.url\) !== "studio:tools"/);
});

test("an older Decision API settings response cannot replace a newer one", () => {
  const refresh = MCP_COMPOSER_BUTTON.match(
    /const refresh = useCallback\(([\s\S]*?)\n    \},\n    \[threadId, projectId, projectApps\],\n  \);/,
  )?.[1];
  assert.ok(refresh);
  const settingsRequest = refresh.match(
    /loadSystemOneSettings\(\)\.then\(([\s\S]*?)\n      \);/,
  )?.[1];
  assert.ok(settingsRequest);
  assert.equal(
    settingsRequest.match(
      /decisionsRefreshGenerationRef\.current !== decisionsGeneration/g,
    )?.length,
    2,
  );
  assert.match(MCP_COMPOSER_BUTTON, /subscribeSystemOneSettings\(\(settings\) =>/);
  assert.match(
    SYSTEMONE_API,
    /new CustomEvent\(SYSTEMONE_SETTINGS_EVENT, \{ detail: settings \}\)/,
  );
});

test("turning MCP back on restores only allowed apps and ignores a late list for another chat", async () => {
  const { loadWithStubs } = await import("./helpers/module-stubs.ts");
  const selections: string[][] = [];
  const state = {
    activeThreadId: "chat", activeProjectId: "project", mcpChatEpoch: 1,
    mcpChatServerIds: [] as string[],
    selectMcpServers: (ids: string[]) => selections.push(ids),
  };
  const { setMcpEnabledForChat } = loadWithStubs<typeof import("../src/features/chat/mcp-chat-selection.ts")>(
    new URL("../src/features/chat/mcp-chat-selection.ts", import.meta.url),
    {
      sonner: { toast: { error: assert.fail } },
      "./stores/chat-runtime-store": { useChatRuntimeStore: { getState: () => ({ ...state }) } },
      "./api/chat-api": { getChatProject: async () => ({ mcpServerIds: [
        ...Array.from({ length: 64 }, (_, i) => "disabled-" + i), "docs", "excluded",
      ] }) },
      "./api/chat-adapter": {
        resolveProjectId: async () => "project",
        mcpServerScope: (_thread: string, ids?: string[]) => ({
          mcp_server_ids: ids ? ids.slice(0, 64).filter((id) => id !== "excluded") : ["docs", "elsewhere"],
        }),
      },
      "./api/mcp-servers-api": {
        listMcpServers: async () => ["docs", "disabled-0", "elsewhere", "excluded"].map(
          (id) => ({ id, is_enabled: !id.startsWith("disabled") }),
        ),
      },
    },
  );
  assert.equal(await setMcpEnabledForChat(true), true);
  const pending = setMcpEnabledForChat(true);
  state.mcpChatEpoch++;
  assert.equal(await pending, false);
  assert.deepEqual(selections, [["docs"]]);
});
