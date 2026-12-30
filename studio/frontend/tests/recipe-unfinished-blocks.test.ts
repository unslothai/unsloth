// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import type { NodeConfig } from "../src/features/recipe-studio/types/index.ts";
import type { RecipePayload } from "../src/features/recipe-studio/utils/payload/types.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
register(
  `data:text/javascript,${encodeURIComponent(`export const resolve = (specifier, context, next) =>
    specifier === "./render-dialog"
      ? { shortCircuit: true, url: "data:text/javascript,export const renderBlockDialog = null;" }
      : next(specifier, context);`)}`,
);

const { useRecipeStudioStore } = await import(
  "../src/features/recipe-studio/stores/recipe-studio.ts"
);
const { buildStudioPayload } = await import(
  "../src/features/recipe-studio/utils/payload/index.ts"
);
const { importRecipePayload } = await import(
  "../src/features/recipe-studio/utils/import/index.ts"
);
const { recipeForSharing } = await import(
  "../src/features/recipe-studio/utils/share-recipe.ts"
);

const store = () => useRecipeStudioStore.getState();
type Fields = Record<string, unknown>;
type Add = () => void;

const save = () => buildStudioPayload(store());
const saved = () => JSON.parse(JSON.stringify(save().payload)) as RecipePayload;

function reopen(payload: unknown = saved(), options = { saved: true }) {
  const { errors, snapshot } = importRecipePayload(JSON.stringify(payload), {
    ...options,
    preserveUnstructuredUploads: options.saved,
  });
  assert.deepEqual(errors, []);
  assert.ok(snapshot);
  store().resetRecipe();
  store().loadRecipe(snapshot);
}

/** Adds one block to an empty recipe, then an LLM step linked from it where the canvas allows that. */
function openWith(add: Add, edit: Fields, link = true) {
  store().resetRecipe();
  add();
  const [block] = Object.values(store().configs).slice(-1);
  store().updateConfig(block.id, edit as Partial<NodeConfig>);
  if (link) {
    store().addExpressionNode(undefined, false);
    const [other] = Object.values(store().configs).slice(-1);
    store().updateConfig(other.id, { name: "linked", expr: "fixed" } as never);
    useRecipeStudioStore.setState((state) => ({
      edges: [
        ...state.edges,
        {
          id: "e-link",
          source: block.id,
          target: other.id,
          type: "canvas",
          sourceHandle: "data-out",
          targetHandle: "data-in",
        },
      ],
    }));
  }
}

/** What the user sees of a recipe: every block's settings and place, and the links by name. */
function shown() {
  const { configs, nodes, edges, processors } = store();
  // A recipe never keeps the source's own name.
  const name = (config: NodeConfig) =>
    config.kind === "seed" ? "seed" : config.name;
  const filled = (config: NodeConfig) =>
    Object.fromEntries(
      Object.entries(config).filter(
        ([key, value]) =>
          key !== "id" && value !== undefined && value !== false && value !== "",
      ),
    );
  return JSON.parse(
    JSON.stringify({
      blocks: Object.values(configs)
        .map((config) => ({
          ...filled(config),
          name: name(config),
          at: nodes.find((node) => node.id === config.id)?.position,
        }))
        .sort((a, b) => a.name.localeCompare(b.name)),
      links: edges
        .map((edge) => `${name(configs[edge.source])}>${name(configs[edge.target])}`)
        .sort(),
      processors: processors.map(({ name, template }) => ({ name, template })),
    }),
  );
}

const errorsNow = () =>
  save()
    .errors.map((error) => error.replaceAll("seed_1", "seed"))
    .sort();

const sampler = (type: string): Add => () =>
  store().addSamplerNode(type as never, undefined, false);
const seed = (type: string): Add => () =>
  store().addSeedNode(type as never, undefined, false);
const llm = (type: string): Add => () =>
  store().addLlmNode(type as never, undefined, false);
const check = (type: string): Add => () =>
  store().addValidatorNode(type as never, undefined, false);
const tools: Add = () => store().addToolProfileNode(undefined, false);
const model: Add = () => store().addModelConfigNode(undefined, false);
const provider: Add = () => store().addModelProviderNode(undefined, false);

const github = { github_repo_slug: "unslothai/unsloth", github_token: "ghp_x" };
const stdio = {
  id: "m1",
  name: "docs",
  provider_type: "stdio",
  command: "npx",
  args: ["-y", "docs-mcp"],
  env: [{ key: "TOKEN", value: "secret-value" }],
};
const half = (more: Fields) => ({ ...stdio, id: "m2", name: "half", ...more });
const score = (name: string, options: [string, string][]) => ({
  name,
  description: name && "How good it is",
  options: options.map(([value, description]) => ({ value, description })),
});

const STATES: [string, Add, Fields][] = [
  ["GitHub source, as added", seed("seed_github"), {}],
  ["GitHub source, half a repo", seed("seed_github"), { ...github, github_repo_slug: "unslothai/" }],
  ["GitHub source, items per repo cleared", seed("seed_github"), { ...github, github_limit: "" }],
  ["GitHub source, comments per item cleared", seed("seed_github"), { ...github, github_max_comments_per_item: "" }],
  ["Hugging Face source, as added", seed("seed_hf"), {}],
  ["Hugging Face source, picked and not loaded", seed("seed_hf"), { hf_repo_id: "org/data", hf_split: "train", hf_token: "hf_x" }],
  ["Hugging Face source, range end cleared", seed("seed_hf"), { hf_repo_id: "org/data", hf_path: "datasets/org/data/a.parquet", selection_type: "index_range", selection_start: "3", selection_end: "" }],
  ["Local file source, partition cleared", seed("seed_local"), { hf_path: "/data/a.csv", local_file_name: "a.csv", selection_type: "partition_block", selection_num_partitions: "" }],
  ["Documents source, as added", seed("seed_unstructured"), {}],
  ["Documents source, chunk size cleared", seed("seed_unstructured"), { hf_path: "/data/a.txt", resolved_paths: ["/data/a.txt"], unstructured_chunk_size: "" }],
  ["Tool access, as added", tools, {}],
  ["Tool access, one server without a command", tools, { mcp_providers: [stdio, half({ command: "" })], allow_tools: ["search"] }],
  ["Tool access, one server without an address", tools, { mcp_providers: [half({ provider_type: "sse", endpoint: "", api_key: "k" })] }],
  ["Tool access, one server without a name", tools, { mcp_providers: [stdio, half({ name: "" })] }],
  ["LLM judge, as added", llm("judge"), {}],
  ["LLM judge, second criterion half filled", llm("judge"), { prompt: "Rate", scores: [score("Fit", [["1", "bad"], ["2", ""]]), score("", [["", ""]])] }],
  ["LLM structured, invalid JSON", llm("structured"), { prompt: "p", output_format: '{"a": ' }],
  ["LLM text, image context without a column", llm("text"), { prompt: "p", image_context: { enabled: true, column_name: "" } }],
  ["Category, one weight missing", sampler("category"), { values: ["a", "b"], weights: [1, null] }],
  ["Category, rule without values", sampler("category"), { values: ["a", "b"], conditional_params: { "x == 1": { sampler_type: "category", values: [] } } }],
  ["Subcategory, as added", sampler("subcategory"), {}],
  ["Uniform, low cleared", sampler("uniform"), { low: "" }],
  ["Uniform, low half typed", sampler("uniform"), { low: "-" }],
  ["Gaussian, spread half typed", sampler("gaussian"), { std: "1e" }],
  ["Bernoulli, chance half typed", sampler("bernoulli"), { p: "0.x" }],
  ["Datetime, unit cleared", sampler("datetime"), { datetime_unit: "" }],
  ["Timedelta, range half typed", sampler("timedelta"), { dt_min: "-" }],
  ["UUID", sampler("uuid"), {}],
  ["Person, age range half typed", sampler("person"), { person_age_range: "18-", person_sex: "Mal" }],
  ["Expression, as added", () => store().addExpressionNode(undefined, false), {}],
  ["Image, as added", () => store().addImageNode(undefined, false), {}],
  ["Python check, batch size cleared", check("validator_python"), { batch_size: "" }],
  ["JS check, as added", check("validator_oxc"), {}],
  ["Note", () => store().addMarkdownNoteNode(undefined, false), {}],
  ["Model provider, invalid headers", provider, { is_local: false, endpoint: "http://x/v1", extra_headers: '{"X-A": ' }],
  ["Model preset, invalid extra body", model, { model: "m", inference_extra_body: "{" }],
];

for (const [name, add, edit] of STATES) {
  test(`reopening keeps: ${name}`, () => {
    openWith(add, edit, name !== "Note");
    const before = shown();
    const errors = errorsNow();
    reopen();
    assert.deepEqual(shown(), before);
    // The run is refused for the same reasons as before.
    assert.deepEqual(errorsNow(), errors);
    const once = saved();
    reopen();
    assert.deepEqual(saved(), once);
  });
}

test("an unfinished schema transform keeps its text", () => {
  for (const edit of [{ template: '{"text": ' }, { template: "[]" }, { name: "" }]) {
    store().resetRecipe();
    store().setProcessors([
      { id: "p1", processor_type: "schema_transform", name: "shape", template: "{}", ...edit },
    ]);
    const before = shown();
    reopen();
    assert.deepEqual(shown(), before);
  }
});

test("a finished recipe is saved as before, without a second copy", () => {
  openWith(tools, { mcp_providers: [stdio] });
  store().addSeedNode("seed_github" as never, undefined, false);
  const source = Object.values(store().configs).find((c) => c.kind === "seed");
  store().updateConfig(source?.id ?? "", github as never);
  assert.deepEqual(save().errors, []);
  assert.equal("unfinished" in saved().ui, false);
});

test("finishing a restored block, renaming it and deleting it", () => {
  openWith(tools, {});
  reopen();
  const block = () =>
    Object.values(store().configs).find((c) => c.kind === "tool_config");
  store().updateConfig(block()?.id ?? "", { name: "search" });
  reopen();
  assert.equal(block()?.name, "search");
  assert.deepEqual(shown().links, ["search>linked"]);
  store().updateConfig(block()?.id ?? "", { mcp_providers: [stdio] } as never);
  assert.equal(saved().ui.unfinished, undefined);
  store().updateConfig(block()?.id ?? "", { mcp_providers: [] } as never);
  store().onNodesChange([{ type: "remove", id: block()?.id ?? "" }]);
  reopen();
  assert.equal(block(), undefined);
});

test("a name that is not usable yet keeps the last usable one", () => {
  openWith(tools, { name: "search" });
  const [block] = Object.values(store().configs);
  store().updateConfig(block.id, { name: "" });
  reopen();
  assert.deepEqual(shown().links, ["search>linked"]);
});

test("source rows are not saved twice", () => {
  openWith(seed("seed_github"), { seed_preview_rows: [{ title: "a" }], seed_columns: ["title"] });
  assert.equal(JSON.stringify(save().payload).split('"title":"a"').length, 2);
  reopen();
  const source = Object.values(store().configs).find((c) => c.kind === "seed");
  assert.deepEqual(source?.kind === "seed" && source.seed_preview_rows, [{ title: "a" }]);
});

test("a recipe saved by an older Studio opens as before", () => {
  openWith(tools, { mcp_providers: [stdio] });
  store().addToolProfileNode(undefined, false);
  const payload = saved();
  delete payload.ui.unfinished;
  reopen(payload);
  const { blocks, links } = shown();
  assert.deepEqual(blocks.map((block: Fields) => block.name), ["linked", "tools_1"]);
  assert.deepEqual(links, ["tools_1>linked"]);
});

test("a shared copy carries no raw settings, and a pasted recipe cannot bring any", () => {
  openWith(tools, { mcp_providers: [stdio, half({ command: "" })] });
  store().addSeedNode("seed_github" as never, undefined, false);
  const source = Object.values(store().configs).find((c) => c.kind === "seed");
  store().updateConfig(source?.id ?? "", { github_token: "ghp_secret" } as never);
  const payload = saved();
  assert.match(JSON.stringify(payload), /ghp_secret/);
  const copy = recipeForSharing(payload);
  assert.doesNotMatch(JSON.stringify(copy), /ghp_secret|secret-value|unfinished/);

  // Marked imported, so the run asks before it starts the command.
  reopen(payload, { saved: false });
  const servers = Object.values(store().configs).flatMap((config) =>
    config.kind === "tool_config" ? config.mcp_providers : [],
  );
  assert.deepEqual(servers.map(({ name, imported }) => [name, imported]), [["docs", true]]);
  // Saving it with an unfinished server beside it keeps the mark.
  const tool = Object.values(store().configs).find((c) => c.kind === "tool_config");
  store().updateConfig(tool?.id ?? "", { mcp_providers: [...servers, half({ command: "" })] } as never);
  reopen();
  const kept = Object.values(store().configs).find((c) => c.kind === "tool_config");
  assert.equal(kept?.kind === "tool_config" && kept.mcp_providers[0].imported, true);
});
