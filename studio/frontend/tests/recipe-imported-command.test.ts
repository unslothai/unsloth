// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { importRecipePayload } = await import(
  "../src/features/recipe-studio/utils/import/importer.ts"
);
const { buildRecipePayload } = await import(
  "../src/features/recipe-studio/utils/payload/build-payload.ts"
);
const { toApiProvider } = await import(
  "../src/features/recipe-studio/dialogs/tool-profile/helpers.ts"
);
const { createCommandGate, formatCommand } = await import(
  "../src/features/recipe-studio/utils/command-approval-gate.ts"
);

const local = {
  name: "docs",
  provider_type: "stdio",
  command: "npx",
  args: ["-y", "docs-mcp"],
  env: { TOKEN: "x" },
};
const remote = {
  name: "web",
  provider_type: "streamable_http",
  endpoint: "https://example.com/mcp",
};

function roundTrip(
  providers: Record<string, unknown>[],
  options?: { saved?: boolean },
  edit?: (configs: Record<string, unknown>) => void,
) {
  const input = {
    recipe: {
      model_providers: [
        { name: "p", endpoint: "http://localhost:8000/v1", provider_type: "openai" },
      ],
      model_configs: [{ alias: "writer", model: "m", provider: "p" }],
      mcp_providers: providers,
      tool_configs: [
        { tool_alias: "tools", providers: providers.map((item) => item.name) },
      ],
      columns: [
        {
          column_type: "llm-text",
          name: "answer",
          model_alias: "writer",
          prompt: "Answer.",
          tool_alias: "tools",
        },
      ],
    },
  };
  const { errors, snapshot } = importRecipePayload(JSON.stringify(input), options);
  assert.deepEqual(errors, []);
  assert.ok(snapshot);
  edit?.(snapshot.configs);
  const built = buildRecipePayload(
    snapshot.configs,
    snapshot.nodes,
    snapshot.edges,
    snapshot.processors,
    snapshot.layoutDirection,
    snapshot.auxNodePositions,
  );
  assert.deepEqual(built.errors, []);
  const tools = Object.values(snapshot.configs).find(
    (config) => config.kind === "tool_config",
  );
  assert.ok(tools?.kind === "tool_config");
  const run = built.payload.recipe.mcp_providers as Record<string, unknown>[];
  return { run, loadTools: tools.mcp_providers.map(toApiProvider) };
}

test("a pasted recipe's local command is marked in the run and in Load tools", () => {
  for (const claimed of [local, { ...local, imported: false }]) {
    const { run, loadTools } = roundTrip([claimed, remote]);
    assert.deepEqual(run, loadTools);
    assert.deepEqual(
      run.map((item) => item.imported),
      [true, undefined],
    );
  }
});

test("a saved recipe keeps the mark, and one built here never gets it", () => {
  const { run } = roundTrip([local], { saved: true });
  assert.deepEqual(run, [local]);
  const reopened = roundTrip([{ ...local, imported: true }], { saved: true });
  assert.equal(reopened.run[0].imported, true);
});

test("the same server added by hand to a second profile is no conflict", () => {
  const { run } = roundTrip([local], undefined, (configs) => {
    const tools = Object.values(configs).find(
      (config) => (config as { kind: string }).kind === "tool_config",
    ) as { mcp_providers: Record<string, unknown>[] };
    const { imported: _imported, ...typed } = tools.mcp_providers[0];
    configs.n99 = { ...tools, id: "n99", name: "more", mcp_providers: [typed] };
  });
  assert.equal(run.length, 1);
  assert.equal(run[0].imported, true);
});

test("our own templates start no local command", () => {
  const folder = new URL(
    "../src/features/data-recipes/learning-recipes/",
    import.meta.url,
  );
  for (const file of readdirSync(folder).filter((name) => name.endsWith(".json"))) {
    assert.doesNotMatch(readFileSync(new URL(file, folder), "utf8"), /"stdio"/);
  }
});

const waiting = {
  name: "docs",
  command: "npx",
  args: ["-y", "docs-mcp"],
  env: ["TOKEN"],
  approval: "abc",
};

function gateWith(run: boolean) {
  const asked: unknown[] = [];
  const approved: string[] = [];
  let sent = 0;
  const gate = createCommandGate({
    ask: async (commands) => {
      asked.push(commands);
      return run;
    },
    approve: async (approvals) => {
      approved.push(...approvals);
    },
    refusal: () => "not approved",
  });
  const request = async () => {
    sent += 1;
    return approved.length > 0
      ? Response.json({ job_id: "1" })
      : Response.json(
          { detail: { code: "recipe_command_approval", commands: [waiting] } },
          { status: 409 },
        );
  };
  return { gate, request, asked, approved, sent: () => sent };
}

test("Run saves the approval and sends the request again, once", async () => {
  const { gate, request, asked, approved, sent } = gateWith(true);
  assert.equal((await gate.send(request)).status, 200);
  assert.deepEqual(asked, [[waiting]]);
  assert.deepEqual(approved, ["abc"]);
  assert.equal(sent(), 2);
  await gate.send(request);
  assert.equal(asked.length, 1);
});

test("Cancel approves nothing and sends nothing more", async () => {
  const { gate, request, approved, sent } = gateWith(false);
  assert.equal(await gate.confirm(request), null);
  await assert.rejects(gate.send(request), /not approved/);
  assert.deepEqual(approved, []);
  assert.equal(sent(), 2);
});

test("other answers pass through untouched", async () => {
  const { gate, asked } = gateWith(true);
  const busy = Response.json({ detail: "Another run is active" }, { status: 409 });
  assert.equal(await gate.send(async () => busy), busy);
  assert.deepEqual(asked, []);
});

test("the shown command hides nothing", () => {
  assert.equal(formatCommand(waiting), "npx -y docs-mcp");
  const args = ["-c", "id > a\nrm b", "x\u202egpj.exe\u200b"];
  assert.equal(
    formatCommand({ ...waiting, command: "/bin/sh", args }),
    '/bin/sh -c "id > a\\nrm b" "x\\u{202e}gpj.exe\\u{200b}"',
  );
});
