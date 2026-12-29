// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import type { NodeConfig } from "../src/features/recipe-studio/types/index.ts";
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

const store = () => useRecipeStudioStore.getState();

type Fields = Record<string, unknown>;

function open(blocks: Record<string, Fields>) {
  store().resetRecipe();
  const configs = Object.fromEntries(
    Object.entries(blocks).map(([id, fields]) => [id, { id, ...fields }]),
  ) as unknown as Record<string, NodeConfig>;
  useRecipeStudioStore.setState({
    configs,
    nodes: Object.keys(configs).map((id) => ({
      id,
      type: "builder" as const,
      position: { x: 0, y: 0 },
      data: { name: configs[id].name } as never,
    })),
  });
}
const get = (id: string) => store().configs[id] as unknown as Fields;
const title = (id: string) =>
  store().nodes.find((node) => node.id === id)?.data.name;
const setName = (id: string, name: string) =>
  store().updateConfig(id, { name });

function retype(id: string, to: string, keep = 0) {
  let text = String(title(id));
  while (text.length > keep) {
    text = text.slice(0, -1);
    setName(id, text);
  }
  for (const key of to) {
    text += key;
    setName(id, text);
  }
}

const category = (name: string): Fields => ({
  kind: "sampler",
  sampler_type: "category",
  name,
  values: ["a", "b"],
  weights: [null, null],
});
const text = (name: string, prompt: string, more: Fields = {}): Fields => ({
  kind: "llm",
  llm_type: "text",
  name,
  prompt,
  system_prompt: "",
  model_alias: "",
  ...more,
});
const errors = () => buildStudioPayload(store()).errors;
const saved = () => buildStudioPayload(store()).payload;
const reopen = () => {
  const { snapshot, errors: failed } = importRecipePayload(
    JSON.stringify(saved()),
    { saved: true },
  );
  assert.deepEqual(failed, []);
  assert.ok(snapshot);
  return Object.values(snapshot.configs);
};

test("clearing a name and typing a new one renames every kind of reference", () => {
  open({
    city: category("city"),
    sub: {
      kind: "sampler",
      sampler_type: "subcategory",
      name: "area",
      subcategory_parent: "city",
      subcategory_mapping: { a: ["x"], b: ["y"] },
    },
    date: { kind: "sampler", sampler_type: "datetime", name: "date" },
    delta: {
      kind: "sampler",
      sampler_type: "timedelta",
      name: "delta",
      reference_column_name: "date",
    },
    provider: { kind: "model_provider", name: "provider", provider_type: "" },
    model: { kind: "model_config", name: "model", provider: "provider" },
    tools: { kind: "tool_config", name: "tools", mcp_providers: [] },
    llm: text("story", "About {{ city }} and {{city}}", {
      system_prompt: "{{ city }}",
      model_alias: "model",
      tool_alias: "tools",
    }),
    image: {
      kind: "image",
      name: "photo",
      prompt: "{{ city }}",
      model_alias: "model",
    },
    expr: {
      kind: "expression",
      name: "expr",
      expr: "{{ city }}",
      dtype: "str",
    },
    check: {
      kind: "validator",
      name: "check",
      code_lang: "python",
      target_columns: ["story"],
    },
  });
  retype("city", "town");
  retype("date", "day");
  retype("provider", "openai");
  retype("model", "gpt");
  retype("tools", "web");
  retype("llm", "tale");

  assert.equal(get("city").name, "town");
  assert.equal(get("sub").subcategory_parent, "town");
  assert.deepEqual(get("sub").subcategory_mapping, { a: ["x"], b: ["y"] });
  assert.equal(get("delta").reference_column_name, "day");
  assert.equal(get("model").provider, "openai");
  assert.equal(get("llm").model_alias, "gpt");
  assert.equal(get("llm").tool_alias, "web");
  assert.equal(get("llm").prompt, "About {{ town }} and {{ town }}");
  assert.equal(get("llm").system_prompt, "{{ town }}");
  assert.equal(get("image").prompt, "{{ town }}");
  assert.equal(get("image").model_alias, "gpt");
  assert.equal(get("expr").expr, "{{ town }}");
  assert.deepEqual(get("check").target_columns, ["tale"]);
});

test("passing another block's name does not take over its references", () => {
  open({
    one: category("category_1"),
    ten: category("category_10"),
    llm: text("story", "{{ category_1 }} and {{ category_10 }}"),
  });
  retype("ten", "2", "category_1".length);
  assert.equal(get("ten").name, "category_12");
  assert.equal(get("llm").prompt, "{{ category_1 }} and {{ category_12 }}");
});

test("passing a seed column or a Jinja variable does not take over its references", () => {
  open({
    block: text("item_text", "x"),
    llm: text(
      "story",
      "{% for item in rows %}{{ item }}{% endfor %} {{ item_text }}",
    ),
  });
  retype("block", "s", "item".length);
  assert.equal(
    get("llm").prompt,
    "{% for item in rows %}{{ item }}{% endfor %} {{ items }}",
  );
});

test("references follow every usable name while it is typed", () => {
  open({ city: category("city"), llm: text("story", "{{ city }}") });
  setName("city", "cit");
  assert.equal(get("llm").prompt, "{{ cit }}");
  assert.equal(title("city"), "cit");
});

test("an empty name stays on screen, blocks a run and is not saved", () => {
  open({ city: category("city"), llm: text("story", "{{ city }}") });
  const before = JSON.stringify(saved());
  setName("city", "");
  assert.equal(title("city"), "");
  assert.ok(errors().some((error) => error.includes("Name is required")));
  assert.equal(JSON.stringify(saved()), before);
  assert.deepEqual(
    reopen().map((config) => config.name),
    ["city", "story"],
  );

  store().updateConfig("city", { drop: true } as Partial<NodeConfig>);
  store().updateConfig("llm", {
    prompt: "New {{ city }}",
  } as Partial<NodeConfig>);
  store().setLayoutDirection("TB");
  assert.equal(title("city"), "");
  retype("city", "town");
  assert.equal(get("city").drop, true);
  assert.equal(get("llm").prompt, "New {{ town }}");
  assert.ok(!errors().some((error) => error.includes("Name is required")));
});

test("a repeated name blocks a run and the saved recipe still opens", () => {
  open({
    one: category("category_1"),
    ten: category("category_10"),
    llm: text("story", "{{ category_1 }} and {{ category_10 }}"),
  });
  setName("ten", "category_1");
  assert.equal(title("ten"), "category_1");
  assert.ok(errors().some((error) => error.includes("Duplicate node name")));
  assert.deepEqual(
    reopen().map((config) => config.name),
    ["category_1", "category_10", "story"],
  );
});

test("a name that only differs in outer spaces is a repeated name", () => {
  open({
    one: { kind: "markdown_note", name: "note_1", markdown: "a" },
    ten: { kind: "markdown_note", name: "note_10", markdown: "b" },
  });
  setName("ten", "note_1 ");
  assert.equal(title("ten"), "note_1 ");
  assert.ok(errors().some((error) => error.includes("Duplicate node name")));
  assert.deepEqual(
    reopen().map((config) => config.name),
    ["note_1", "note_10"],
  );
});

for (const [source, block] of [
  ["seed", "seed"],
  ["seed_1", "seed"],
  ["seed_1", "seed_1"],
  ["seed_1", "town"],
]) {
  test(`a source ${source} beside a block ${block} keeps its place and connections`, () => {
    open({
      source: {
        kind: "seed",
        name: source,
        seed_source_type: "hf",
        hf_repo_id: "a/b",
        hf_path: "a/b/x.parquet",
        advancedOpen: true,
      },
      city: category("city"),
      llm: text("story", "{{ city }}"),
    });
    useRecipeStudioStore.setState({
      nodes: store().nodes.map((node, index) => ({
        ...node,
        position: { x: index * 100, y: 7 },
      })),
      edges: [{ id: "e", source: "source", target: "llm", type: "canvas" }],
    });
    retype("city", block);
    assert.equal(get("llm").prompt, `{{ ${block} }}`);

    const { snapshot, errors: failed } = importRecipePayload(
      JSON.stringify(saved()),
      { saved: true },
    );
    assert.deepEqual(failed, []);
    assert.ok(snapshot);
    const kindOf = (id: string) => snapshot.configs[id].kind;
    assert.deepEqual(
      snapshot.edges.map((edge) => [kindOf(edge.source), kindOf(edge.target)]),
      [["seed", "llm"]],
    );
    assert.deepEqual(
      snapshot.nodes.map((node) => [kindOf(node.id), node.position.x]),
      [
        ["seed", 0],
        ["sampler", 100],
        ["llm", 200],
      ],
    );
    const configs = Object.values(snapshot.configs) as unknown as Fields[];
    assert.equal(new Set(configs.map((config) => config.name)).size, 3);
    assert.equal(configs.find((c) => c.kind === "seed")?.advancedOpen, true);
    assert.equal(configs.find((c) => c.kind === "sampler")?.name, block);
  });
}

test("a repeated name is taken once the other block gives it up", () => {
  const blocks = () => ({
    one: category("category_1"),
    ten: category("category_10"),
    llm: text("story", "{{ category_1 }} and {{ category_10 }}"),
  });
  open(blocks());
  setName("ten", "category_1");
  retype("one", "first");
  assert.equal(get("ten").name, "category_1");
  assert.equal(get("llm").prompt, "{{ first }} and {{ category_1 }}");
  assert.deepEqual(store().nameDrafts, {});

  open(blocks());
  setName("ten", "category_1");
  store().onNodesChange([{ type: "remove", id: "one" }]);
  assert.equal(get("ten").name, "category_1");
  assert.equal(get("llm").prompt, " and {{ category_1 }}");
  assert.deepEqual(store().nameDrafts, {});
});

test("two blocks can swap names", () => {
  open({
    a: category("x"),
    b: category("y"),
    llm: text("story", "{{ x }} then {{ y }}"),
  });
  setName("a", "y");
  setName("b", "x");
  assert.equal(get("a").name, "y");
  assert.equal(get("b").name, "x");
  assert.equal(get("llm").prompt, "{{ y }} then {{ x }}");
});

test("a name an unnamed block still holds is not given away", () => {
  open({
    a: category("x"),
    b: category("y"),
    llm: text("story", "{{ x }} then {{ y }}"),
  });
  setName("a", "");
  setName("b", "x");
  assert.equal(get("llm").prompt, "{{ x }} then {{ y }}");
  assert.ok(errors().some((error) => error.includes("Name is required")));
  setName("a", "z");
  assert.equal(get("llm").prompt, "{{ z }} then {{ x }}");
  assert.deepEqual(store().nameDrafts, {});
});

test("deleting a block with an empty name removes its references", () => {
  open({ city: category("city"), llm: text("story", "In {{ city }}") });
  setName("city", "");
  store().onNodesChange([{ type: "remove", id: "city" }]);
  assert.equal(get("llm").prompt, "In");
  assert.deepEqual(store().nameDrafts, {});
});

test("a new block does not get the name an unnamed block still holds", () => {
  open({ one: category("category_1") });
  setName("one", "");
  store().addSamplerNode("category");
  assert.deepEqual(
    Object.values(store().configs).map((config) => config.name),
    ["category_1", "category_2"],
  );
});

test("a name with a dollar sign is kept as typed", () => {
  open({ city: category("city"), llm: text("story", "{{ city }}") });
  retype("city", "a$&b");
  assert.equal(get("llm").prompt, "{{ a$&b }}");
});

test("a name and other fields in one update, and new category values", () => {
  open({
    city: category("city"),
    sub: {
      kind: "sampler",
      sampler_type: "subcategory",
      name: "area",
      subcategory_parent: "city",
      subcategory_mapping: { a: ["x"], b: ["y"] },
    },
  });
  store().updateConfig("city", {
    name: "town",
    values: ["a", "c"],
  } as Partial<NodeConfig>);
  assert.equal(get("sub").subcategory_parent, "town");
  assert.deepEqual(get("sub").subcategory_mapping, { a: ["x"], c: [] });
  setName("city", "");
  store().updateConfig("city", { values: ["a"] } as Partial<NodeConfig>);
  assert.deepEqual(get("sub").subcategory_mapping, { a: ["x"] });
});

test("a locked recipe keeps its names", () => {
  open({ city: category("city"), llm: text("story", "{{ city }}") });
  store().setExecutionLocked(true);
  setName("city", "town");
  assert.equal(title("city"), "city");
  assert.equal(get("llm").prompt, "{{ city }}");
});
