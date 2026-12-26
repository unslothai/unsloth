// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { importRecipePayload } = await import(
  "../src/features/recipe-studio/utils/import/importer.ts"
);
const { buildRecipePayload } = await import(
  "../src/features/recipe-studio/utils/payload/build-payload.ts"
);
const { recipeForSharing } = await import(
  "../src/features/recipe-studio/utils/share-recipe.ts"
);

type Entry = Record<string, unknown>;
type Shared = {
  recipe: {
    model_providers: Entry[];
    model_configs: Entry[];
    mcp_providers: Entry[];
    seed_config: { source: Entry };
  };
};

function rebuild(input: unknown): Shared {
  const { errors, snapshot } = importRecipePayload(JSON.stringify(input), {
    saved: true,
  });
  assert.deepEqual(errors, []);
  assert.ok(snapshot);
  const built = buildRecipePayload(
    snapshot.configs,
    snapshot.nodes,
    snapshot.edges,
    snapshot.processors,
    snapshot.layoutDirection,
    snapshot.auxNodePositions,
  );
  assert.deepEqual(built.errors, []);
  return JSON.parse(JSON.stringify(built.payload));
}

function studioPayload(parts: {
  provider?: Entry;
  extraBody?: Entry;
  mcp?: Entry[];
  source?: Entry;
}): Shared {
  const mcp = parts.mcp ?? [];
  return rebuild({
    recipe: {
      model_providers: [
        {
          name: "gateway",
          endpoint: "https://llm.example/v1",
          provider_type: "openai",
          ...parts.provider,
        },
      ],
      model_configs: [
        {
          alias: "writer",
          model: "m",
          provider: "gateway",
          inference_parameters: { extra_body: parts.extraBody ?? {} },
        },
      ],
      mcp_providers: mcp,
      tool_configs: mcp.length
        ? [{ tool_alias: "tools", providers: mcp.map((item) => item.name) }]
        : [],
      ...(parts.source && { seed_config: { source: parts.source } }),
      columns: [
        {
          column_type: "llm-text",
          name: "answer",
          model_alias: "writer",
          prompt: "Answer.",
          ...(mcp.length > 0 && { tool_alias: "tools" }),
        },
      ],
    },
  });
}

function share(payload: unknown): Shared {
  const before = JSON.stringify(payload);
  const shared = recipeForSharing(payload) as Shared;
  assert.equal(JSON.stringify(payload), before, "the open recipe is untouched");
  assert.deepEqual(recipeForSharing(shared), shared, "sharing twice is the same");
  assert.doesNotMatch(JSON.stringify(shared), /S3CRET/);
  return shared;
}

test("provider headers keep their names, and only harmless values", () => {
  const shared = share(
    studioPayload({
      provider: {
        api_key: "S3CRET",
        api_key_env: "GATEWAY_KEY",
        extra_headers: {
          Authorization: "Bearer S3CRET",
          "X-Team": "S3CRET",
          "HTTP-Referer": "https://my.app",
          "anthropic-version": "2023-06-01",
        },
      },
    }),
  );
  const headers = {
    Authorization: "",
    "X-Team": "",
    "HTTP-Referer": "https://my.app",
    "anthropic-version": "2023-06-01",
  };
  const [provider] = shared.recipe.model_providers;
  assert.deepEqual(provider.extra_headers, headers);
  assert.equal(provider.api_key, undefined);
  assert.equal(provider.api_key_env, "GATEWAY_KEY");
  assert.equal(provider.endpoint, "https://llm.example/v1");
  assert.deepEqual(
    rebuild(shared).recipe.model_providers[0].extra_headers,
    headers,
  );
});

test("request bodies lose credentials and keep their settings", () => {
  const kept = {
    max_tokens: 64,
    stop_token: "</s>",
    prompt_cache_key: "docs",
    reasoning: { effort: "high" },
  };
  const body = {
    ...kept,
    apiKey: "S3CRET",
    data_sources: [{ authentication: { type: "api_key", key: "S3CRET" } }],
    tools: [{ type: "mcp", headers: { "X-Any": "S3CRET" } }],
  };
  const { recipe } = share(
    studioPayload({ provider: { extra_body: body }, extraBody: body }),
  );
  const expected = {
    ...kept,
    apiKey: "",
    data_sources: [{ authentication: { type: "api_key", key: "" } }],
    tools: [{ type: "mcp", headers: { "X-Any": "" } }],
  };
  assert.deepEqual(recipe.model_providers[0].extra_body, expected);
  assert.deepEqual(
    (recipe.model_configs[0].inference_parameters as Entry).extra_body,
    expected,
  );
});

test("addresses lose logins and key parameters", () => {
  const web = (name: string, endpoint: string) => ({
    name,
    provider_type: "streamable_http",
    endpoint,
  });
  const { recipe } = share(
    studioPayload({
      provider: { endpoint: "https://me:S3CRET@localhost:8000/v1" },
      mcp: [
        web("search", "https://mcp.example/mcp/?searchApiKey=S3CRET&profile=a"),
        web("functions", "https://fn.example/mcp?code=S3CRET"),
        web("path", "https://mcp.example/fc-S3CRET0a1b2c3d4e5f6a7b8/v2/mcp"),
        web("account", "https://a.example/accounts/0a1b2c3d4e5f6a7b8c9d0e1f/ai/v1"),
        web("deployment", "https://a.example/openai/deployments/myproductiondeployment2026/v1"),
        web("plain", "https://mcp.example/llama-3-1-8b-instruct-awq-int4/mcp?profile=a"),
      ],
      source: {
        seed_type: "hf",
        path: "datasets/org/name/train.parquet",
        token: "S3CRET",
        endpoint: "https://me:S3CRET@localhost:9000",
      },
    }),
  );
  assert.equal(
    recipe.model_providers[0].endpoint,
    "https://YOUR_VALUE@localhost:8000/v1",
  );
  assert.deepEqual(
    recipe.mcp_providers.map((item) => item.endpoint),
    [
      "https://mcp.example/mcp/?searchApiKey=YOUR_VALUE&profile=a",
      "https://fn.example/mcp?code=YOUR_VALUE",
      "https://mcp.example/YOUR_VALUE/v2/mcp",
      "https://a.example/accounts/0a1b2c3d4e5f6a7b8c9d0e1f/ai/v1",
      "https://a.example/openai/deployments/myproductiondeployment2026/v1",
      "https://mcp.example/llama-3-1-8b-instruct-awq-int4/mcp?profile=a",
    ],
  );
  const { source } = recipe.seed_config;
  assert.equal(source.endpoint, "https://YOUR_VALUE@localhost:9000");
  assert.equal("token" in source, false);
});

test("local server arguments lose credentials and still paste as a command", () => {
  const cases: [string[], string[]][] = [
    [["--api-key", "S3CRET", "--stdio"], ["--api-key", "YOUR_VALUE", "--stdio"]],
    [["--figma-api-key=S3CRET#S3CRET"], ["--figma-api-key=YOUR_VALUE"]],
    [["-e", "API_TOKEN=S3CRET"], ["-e", "API_TOKEN=YOUR_VALUE"]],
    [["postgresql://me:S3CRET@localhost/app"], ["postgresql://YOUR_VALUE@localhost/app"]],
    [["--header", "X-Team: S3CRET"], ["--header", "X-Team: YOUR_VALUE"]],
    [["--header=X-Team: S3CRET"], ["--header=X-Team: YOUR_VALUE"]],
    [["--api-key=${KEY:-S3CRET}"], ["--api-key=YOUR_VALUE"]],
    [["--env=API_TOKEN=S3CRET"], ["--env=API_TOKEN=YOUR_VALUE"]],
    [["--config", '{"apiKey":"S3CRET","n":1}'], ["--config", '{"apiKey":"","n":1}']],
    [["--headers", '{"X-Any":"S3CRET"}'], ["--headers", '{"X-Any":""}']],
    [["sk-S3CRETS3CRETS3CRET"], ["YOUR_VALUE"]],
  ];
  const kept = [
    ["-y", "@scope/server@1.2.0", "/home/me/docs", "--port=80", "--max-tokens", "64"],
    ["--from", "git+ssh://git@github.com/org/repo", "server"],
    ["mcp-remote", "https://a.example/mcp", "--header", "Authorization:${AUTH}"],
    ["run", "-i", "-e", "API_TOKEN", "image"],
    ["API_KEY=${KEY}", "--api-key=${KEY}", "--api-key", "${KEY}", "--env=API_KEY=${KEY}"],
    ["https://${USER}:${PASS}@a.example/mcp?api_key=${KEY}"],
    ["--config", '{"apiKey":"${KEY}"}', "--headers", '{"X-Any":"Bearer ${KEY}"}'],
    ["--config", '{ "path": "/tmp", "port": 3 }', "--env=MODE=fast"],
  ];
  const { recipe } = share(
    studioPayload({
      mcp: [...cases.map(([args]) => args), ...kept].map((args, index) => ({
        name: `s${index}`,
        provider_type: "stdio",
        command: "npx",
        args,
        env: { TOKEN: "S3CRET" },
      })),
    }),
  );
  const expected = [...cases.map(([, args]) => args), ...kept];
  const argsOf = (shared: Shared) =>
    shared.recipe.mcp_providers.map((item) => item.args);
  assert.deepEqual(argsOf({ recipe }), expected);
  assert.deepEqual(argsOf(rebuild({ recipe })), expected);
  for (const item of recipe.mcp_providers) {
    assert.deepEqual(item.env, { TOKEN: "" });
  }
});

test("a long unbroken value is read once, so Copy recipe stays quick", () => {
  const payload = {
    recipe: {
      model_providers: [
        { name: "g", endpoint: "https://llm.example/v1", extra_body: { image: "a".repeat(100_000) } },
      ],
    },
  };
  const started = performance.now();
  assert.deepEqual(recipeForSharing(payload), payload);
  // Reading it again from every letter took over 20 s.
  assert.ok(performance.now() - started < 2_000);
});
