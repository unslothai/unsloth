// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const {
  audioRowDescription,
  catalogById,
  catalogModelOption,
  catalogMoreRows,
  createAudioCatalogStore,
  createAudioSearchStore,
  umbrellaFolderFindings,
} = await import("../src/features/audio/audio-catalog-rows.ts");
const { visibleInterval } = await import("../src/lib/visible-interval.ts");
type Row = Parameters<typeof audioRowDescription>[0];

const REPO = "audio-cpp/audio.cpp-gguf";

function row(over: Partial<Row>): Row {
  const folder = over.folder ?? "New-TTS-GGUF";
  return {
    id: `${REPO}/${folder}`,
    repo_id: REPO,
    folder,
    source: "umbrella",
    display_name: folder,
    family: "new_tts",
    task: "tts",
    workflows: ["speak"],
    tools: Object.fromEntries((over.workflows ?? ["speak"]).map((tool) => [tool, "Q8_0"])),
    description: null,
    languages: null,
    status: "supported",
    size_bytes: 1024,
    downloaded: false,
    unsupported_reason: null,
    ...over,
  };
}

test("More rows skip the seed, UNOFFERED and unsupported rows, and keep Community rows in status order", () => {
  const rows = [
    row({ folder: "Kokoro-82M-GGUF" }),
    row({ folder: "Smart-Turn-v3-GGUF" }),
    row({
      folder: "Broken-GGUF",
      workflows: [],
      unsupported_reason:
        "Unsloth Studio could not tell which model family this is.",
    }),
    row({ folder: "Zeta-GGUF", display_name: "Zeta", status: "wip" }),
    row({ folder: "Beta-GGUF", display_name: "Beta", status: "experimental" }),
    row({ folder: "Alpha-GGUF", display_name: "Alpha" }),
    row({
      id: "Jmica/Drama-3-GGUF",
      repo_id: "Jmica/Drama-3-GGUF",
      folder: "",
      source: "community",
      display_name: "Drama 3",
      status: "community",
      workflows: ["speak", "clone"],
    }),
  ];
  assert.deepEqual(
    catalogMoreRows(rows).map((r) => r.display_name),
    ["Alpha", "Drama 3", "Beta", "Zeta"],
  );
  // Judged against the installed runtime's specs, a supported UNOFFERED folder is listed.
  assert.deepEqual(
    catalogMoreRows(rows, true).map((r) => r.display_name),
    ["Alpha", "Smart-Turn-v3-GGUF", "Drama 3", "Beta", "Zeta"],
  );
});

test("catalogById keys by lower-case id; an option carries name, description and size", () => {
  const byId = catalogById([
    row({ folder: "A-GGUF" }),
    row({ folder: "B-GGUF", workflows: [], unsupported_reason: "no" }),
  ]);
  assert.equal(byId.get(`${REPO}/a-gguf`)?.supported, true);
  assert.equal(byId.get(`${REPO}/b-gguf`)?.supported, false);
  const option = catalogModelOption(
    row({ display_name: "New TTS", size_bytes: 2048 }),
  );
  assert.deepEqual(
    [option.name, option.isGguf, option.sizeBytes, option.description],
    ["New-TTS-GGUF", true, 2048, "New TTS · Speech"],
  );
  const community = catalogModelOption(
    row({
      folder: "",
      id: "Jmica/Drama-3-GGUF",
      display_name: "Jmica/Drama-3-GGUF",
    }),
  );
  assert.deepEqual(
    [community.name, community.description],
    ["Jmica/Drama-3-GGUF", "Speech"],
  );
});

test("audioRowDescription names pages, up to three languages and the status", () => {
  assert.equal(
    audioRowDescription(
      row({
        workflows: ["speak", "clone"],
        languages: ["en", "zh", "ja", "ko", "de"],
        status: "experimental",
      }),
    ),
    "Speech, Copied voice · English, Chinese, Japanese +2 · Experimental",
  );
  for (const languages of [["auto"], null]) {
    assert.equal(
      audioRowDescription(row({ languages, status: null })),
      "Speech",
    );
  }
  assert.equal(
    audioRowDescription(row({ languages: ["zz-not-a-tag-%"] })),
    "Speech · ZZ-NOT-A-TAG-%",
  );
});

test("an unclassified umbrella folder warns; a stale UNOFFERED entry fails", () => {
  const { warnings, failures } = umbrellaFolderFindings(
    new Set(["Kokoro-82M-GGUF", "Brand-New-GGUF"]),
    new Set(["Kokoro-82M-GGUF"]),
    { "Gone-GGUF": "needs a newer audio runtime" },
  );
  assert.equal(warnings.length, 1);
  assert.match(
    warnings[0],
    /'Brand-New-GGUF\/' is not in the bundled seed; Unsloth lists it/,
  );
  assert.deepEqual(failures, [
    `${REPO}: AUDIO_CPP_UNOFFERED_FOLDERS lists 'Gone-GGUF', which the repo no longer has`,
  ]);
});

test("a failed catalog fetch leaves the static seed, with no rows", async () => {
  let calls = 0;
  const store = createAudioCatalogStore(async () => {
    calls += 1;
    throw new Error("offline");
  });
  await store.refresh();
  assert.deepEqual(store.getSnapshot().rows, []);
  assert.equal(store.getSnapshot().source, "static");
  assert.equal(store.getSnapshot().runtimeSpecs, false);
  await store.refresh();
  assert.equal(calls, 1, "a failure is not refetched on every render");
});

test("a fetched catalog notifies and is cached for the TTL", async () => {
  let clock = 0;
  let calls = 0;
  const store = createAudioCatalogStore(
    async () => {
      calls += 1;
      return {
        source: "hub",
        fetched_at: 1,
        runtime_specs: true,
        models: [row({})],
      };
    },
    { now: () => clock },
  );
  let notified = 0;
  store.subscribe(() => {
    notified += 1;
  });
  await store.refresh();
  assert.equal(store.getSnapshot().source, "hub");
  assert.equal(store.getSnapshot().runtimeSpecs, true);
  assert.equal(store.getSnapshot().byId.size, 1);
  await store.refresh();
  clock = 300_001;
  await store.refresh();
  assert.deepEqual([calls, notified], [2, 2]);
});

test("the picker renders the More group with ListLabel through the row filter", () => {
  const src = readSrc(
    "features/model-picker/components/model-selector/pickers.tsx",
  );
  assert.match(
    src,
    /label !== moreLabelOf\(moreRows\[at - 1\]\) \? \(\s*<ListLabel key=\{label\} divider>\s*\{label\}/,
  );
  assert.match(src, /\[\.\.\.recommendedRows, \.\.\.moreRows\]\.map/);
  // More rows join the roving option list in drawn order, so each gets its own option id.
  const keys = src.slice(
    src.indexOf("const hubOptionKeys"),
    src.indexOf("const selectedHubOptionKey"),
  );
  assert.match(
    keys,
    /\.\.\.\[\.\.\.recommendedRows, \.\.\.moreRows\]\s*\.filter\(\(r\) => !loadedRowIds\.has/,
  );
  assert.match(
    src,
    /\.filter\(\(model\) => !rowFilter \|\| rowFilter\(\{ id: model\.id \}\)\)/,
  );
  // The format and fit filters the Recommended rows obey apply to More rows too.
  const more = src.slice(
    src.indexOf("const moreRows"),
    src.indexOf("const recommendedMeta"),
  );
  assert.match(
    more,
    /matchesFormatFilter\(model\.id, model\.isGguf \?\? true, formatFilter\)/,
  );
  assert.match(
    more,
    /!fitOnDeviceOnly \|\|\s*cachedIdFor\(row\.id\) !== null \|\|\s*hfModelFitsDevice\(/,
  );
  // An empty, loading or failed Recommended list still shows the More group.
  assert.match(
    src,
    /recommendedRows\.length \+ moreRows\.length === 0 &&\s*\(recommendedEmpty === "loading" \|\| searchingMore\)/,
  );
  assert.match(
    src,
    /recommendedRows\.length \+ moreRows\.length === 0 &&\s*recommendedEmpty === "failed"/,
  );
  assert.match(src, /recommendedRows\.length \+ moreRows\.length === 0 \?/);
  const selector = readSrc(
    "features/model-picker/components/model-selector.tsx",
  );
  assert.equal(selector.match(/moreModels=\{moreModels\}/g)?.length, 2);
  assert.match(
    readSrc("features/audio/hooks/use-audio-catalog.ts"),
    /createAudioCatalogStore\(fetchAudioCatalog\)/,
  );
});

test("a visible page refreshes the catalog, a hidden one only when it is shown again", async (t) => {
  const hook = readSrc("features/audio/hooks/use-audio-catalog.ts");
  assert.match(hook, /return visibleInterval\(\(\) => void store\.refresh\(\), CATALOG_POLL_MS\)/);
  assert.match(readSrc("features/audio/audio-page.tsx"), /useAudioCatalog\(active\)/);
  t.mock.timers.enable({ apis: ["setInterval", "Date"], now: 1_000_000 });
  const page = Object.assign(new EventTarget(), { hidden: false });
  const globals = globalThis as unknown as Record<string, unknown>;
  const kept = [globals.document, globals.window];
  [globals.document, globals.window] = [page, globalThis];
  let calls = 0;
  const store = createAudioCatalogStore(async () => {
    calls += 1;
    return { source: "hub", fetched_at: 1, runtime_specs: false, models: [row({})] };
  });
  const minutes = async (count: number) => {
    for (let step = 0; step < count * 2; step += 1) {
      t.mock.timers.tick(30_000);
      await new Promise((next) => setImmediate(next));
    }
  };
  const show = async (hidden: boolean) => {
    page.hidden = hidden;
    page.dispatchEvent(new Event("visibilitychange"));
    await new Promise((next) => setImmediate(next));
  };
  try {
    const stop = visibleInterval(() => void store.refresh(), 30_000);
    await minutes(15);
    assert.equal(calls, 3);
    await show(true);
    await minutes(15);
    assert.equal(calls, 3);
    await show(false);
    assert.equal(calls, 4);
    stop();
    await minutes(15);
    assert.equal(calls, 4);
  } finally {
    [globals.document, globals.window] = kept;
  }
});

test("a saved or cached catalog is re-asked after the retry interval, not the TTL", async () => {
  let clock = 0;
  let calls = 0;
  const store = createAudioCatalogStore(
    async () => {
      calls += 1;
      return { source: "saved", fetched_at: 1, runtime_specs: false, models: [row({})] };
    },
    { now: () => clock },
  );
  await store.refresh();
  clock = 30_001;
  await store.refresh();
  assert.equal(calls, 2);
});

test("a search that fails says so, and the same words can be asked again", async () => {
  let up = false;
  const store = createAudioSearchStore(async () => {
    if (!up) throw new Error("Could not reach Hugging Face.");
    return { models: [row({})], pending: 0 };
  });
  await store.search("voice");
  assert.equal(store.getSnapshot().error, "Could not reach Hugging Face.");
  assert.equal(store.getSnapshot().searching, false);
  up = true;
  await store.search("voice");
  assert.equal(store.getSnapshot().error, null);
  assert.equal(store.getSnapshot().rows.length, 1);
});

test("a search that ends with rows still pending is not kept as the whole answer", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let asked = 0;
  let pending = 1;
  const store = createAudioSearchStore(async () => {
    asked += 1;
    return { models: [], pending };
  });
  const first = store.search("voice");
  for (let round = 0; round < 120; round += 1) {
    await new Promise((done) => setImmediate(done));
    t.mock.timers.tick(250);
  }
  await first;
  assert.equal(asked, 120);
  pending = 0;
  await store.search("voice");
  assert.equal(asked, 121);
  await store.search("voice");
  assert.equal(asked, 121);
});

test("rows show at once, settled rows all together, and a repeated search never shortens them", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 1_000_000 });
  const [a, b] = [row({ folder: "A-GGUF" }), row({ folder: "B-GGUF" })];
  let answers = [
    { models: [a], pending: 2 },
    { models: [a, b], pending: 1 },
    { models: [a, b], pending: 0 },
  ];
  const store = createAudioSearchStore(async () => answers.shift()!);
  const seen: string[] = [];
  store.subscribe(() => {
    const { rows, settledRows } = store.getSnapshot();
    const now = `${rows.length}/${settledRows.length}`;
    if (seen.at(-1) !== now) seen.push(now);
  });
  const run = async (step: number) => {
    const done = store.search("");
    for (let round = 0; round < 4; round += 1) {
      await new Promise((next) => setImmediate(next));
      t.mock.timers.tick(step);
    }
    await done;
  };
  await run(250);
  assert.deepEqual(seen, ["0/0", "1/0", "2/0", "2/2"]);
  t.mock.timers.tick(300_000);
  answers = [
    { models: [a], pending: 1 },
    { models: [a, b], pending: 0 },
  ];
  await run(250);
  assert.deepEqual(seen, ["0/0", "1/0", "2/0", "2/2"]);
  t.mock.timers.tick(300_000);
  answers = [
    { models: [a, b], pending: 1 },
    { models: [a], pending: 1 },
    { models: [a, b], pending: 0 },
  ];
  await run(6000);
  // A slow Hugging Face: after 6 seconds the settled list takes what is there.
  assert.deepEqual(seen, ["0/0", "1/0", "2/0", "2/2", "1/1", "2/2"]);
});

test("a search that fails halfway still shows the found rows in the settled list", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 1_000_000 });
  let asked = 0;
  const store = createAudioSearchStore(async () => {
    asked += 1;
    if (asked > 1) throw new Error("away");
    return { models: [row({})], pending: 1 };
  });
  const done = store.search("");
  await new Promise((next) => setImmediate(next));
  t.mock.timers.tick(250);
  await done;
  const { error, settledRows } = store.getSnapshot();
  assert.deepEqual([error, settledRows.length], ["away", 1]);
});

test("a search that Hugging Face only partly answered is asked again", async () => {
  let asked = 0;
  const store = createAudioSearchStore(async () => {
    asked += 1;
    return { models: [row({})], pending: 0, complete: asked > 1 };
  });
  await store.search("");
  assert.equal(store.getSnapshot().rows.length, 1);
  await store.search("");
  await store.search("");
  assert.equal(asked, 2);
});
