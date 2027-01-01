// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "./helpers/typescript.mjs";
import { open, react, type Props } from "./helpers/component-view.ts";
import { readSrc } from "./helpers/kit.ts";
import {
  prepareComparePaneRun,
  registerComparePaneRunPreparer,
} from "../src/features/chat/compare-run-ownership.ts";
import {
  composerDraftKey,
  NEW_COMPARE_DRAFT_ID,
} from "../src/features/chat/utils/composer-draft.ts";

const source = ts.createSourceFile(
  "chat-page.tsx",
  readSrc("features/chat/chat-page.tsx"),
  ts.ScriptTarget.Latest,
  true,
  ts.ScriptKind.TSX,
);
const composer = ts.createSourceFile(
  "shared-composer.tsx",
  readSrc("features/chat/shared-composer.tsx"),
  ts.ScriptTarget.Latest,
  true,
  ts.ScriptKind.TSX,
);

function find(root: ts.Node, predicate: (n: ts.Node) => boolean): ts.Node {
  const nodes: ts.Node[] = [];
  function visit(node: ts.Node) {
    if (predicate(node)) nodes.push(node);
    ts.forEachChild(node, visit);
  }
  visit(root);
  assert.equal(nodes.length, 1);
  return nodes[0];
}

function evaluate(code: string, deps: Record<string, unknown>) {
  const js = ts.transpileModule(code, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.React },
  }).outputText;
  return new Function(...Object.keys(deps), js)(...Object.values(deps));
}

const unsentPair = find(
  composer,
  (n) =>
    ts.isVariableDeclaration(n) && n.name.getText(composer) === "unsentPair",
) as ts.VariableDeclaration;
const draftKey = find(
  composer,
  (n) => ts.isVariableDeclaration(n) && n.name.getText(composer) === "draftKey",
) as ts.VariableDeclaration;

type Thread = { id: string; modelType: string };
for (const name of ["LoraCompareContent", "GeneralCompareContent"]) {
  const component = find(
    source,
    (n) => ts.isFunctionExpression(n) && n.name?.text === name,
  );
  const effect = find(
    component,
    (n) =>
      ts.isCallExpression(n) &&
      n.expression.getText(source) === "useEffect" &&
      n.arguments[0]
        ?.getText(source)
        .includes("listStoredChatThreads({ pairId })"),
  ) as ts.CallExpression;
  const prop = find(
    component,
    (n) => ts.isJsxAttribute(n) && n.name.getText(source) === "pairSaved",
  ) as ts.JsxAttribute;
  const expression = (prop.initializer as ts.JsxExpression).expression!;

  for (const scenario of [
    "failed",
    "empty",
    "saved",
    "failed-known-empty",
    "failed-known-saved",
  ] as const) {
    if (name === "GeneralCompareContent" && scenario === "failed") continue;
    test(`${name}: ${scenario} history selects the correct draft scope`, async () => {
      let resolve!: (threads: Thread[]) => void;
      let reject!: (reason: Error) => void;
      const read = new Promise<Thread[]>((yes, no) => {
        resolve = yes;
        reject = no;
      });
      const state: Record<string, unknown> = {
        threadsSettled: false,
        pairSaved:
          scenario === "failed-known-empty"
            ? false
            : scenario === "failed-known-saved"
              ? true
              : undefined,
        baseThreadId: undefined,
        loraThreadId: undefined,
        model1ThreadId: undefined,
        model2ThreadId: undefined,
      };
      const cleanup = evaluate(
        `return (${effect.arguments[0].getText(source)})();`,
        {
          pairId: "saved-pair",
          anyRunning: false,
          comparing: false,
          listedPairRef: {
            current: scenario.startsWith("failed-known") ? "saved-pair" : null,
          },
          busy: false,
          wasBusyRef: { current: true },
          listStoredChatThreads: () => read,
          isExpectedBackgroundChatStorageError: () => true,
          resolveComparePaneThreadIds: (threads: Thread[]) => ({
            first: threads.find((t) => t.modelType === "model1")?.id,
            second: threads.find((t) => t.modelType === "model2")?.id,
          }),
          setThreadsSettled: (value: boolean) => {
            state.threadsSettled = value;
          },
          setPairSaved: (value: boolean | undefined) => {
            state.pairSaved = value;
          },
          setBaseThreadId: (value?: string) => {
            state.baseThreadId = value;
          },
          setLoraThreadId: (value?: string) => {
            state.loraThreadId = value;
          },
          setModel1ThreadId: (value?: string) => {
            state.model1ThreadId = value;
          },
          setModel2ThreadId: (value?: string) => {
            state.model2ThreadId = value;
          },
          setPairLoraModelId: () => {},
          setListedPairId: () => {},
          runLoraRef: { current: undefined },
        },
      );
      if (scenario.startsWith("failed"))
        reject(new Error("history unavailable"));
      else
        resolve(
          scenario === "empty"
            ? []
            : [
                {
                  id: "pane",
                  modelType: name === "LoraCompareContent" ? "base" : "model1",
                },
              ],
        );
      await read.catch(() => {});
      await Promise.resolve();
      await Promise.resolve();
      const pairSaved = evaluate(
        `return (${expression.getText(source)});`,
        state,
      );
      assert.equal(
        pairSaved,
        scenario === "failed"
          ? undefined
          : scenario === "saved" || scenario === "failed-known-saved",
      );
      const key = evaluate(
        `const unsentPair = ${unsentPair.initializer!.getText(composer)}; return ${draftKey.initializer!.getText(composer)};`,
        {
          pairSaved,
          draftId: "saved-pair",
          sentPairId: null,
          pairSubmitted: false,
          shareDraft: false,
          composerDraftKey,
          NEW_COMPARE_DRAFT_ID,
        },
      );
      assert.equal(
        key,
        composerDraftKey(
          scenario === "empty" || scenario === "failed-known-empty"
            ? NEW_COMPARE_DRAFT_ID
            : "saved-pair",
        ),
      );
      assert.equal(
        state.threadsSettled,
        true,
        "failed history still releases shell readiness",
      );
      cleanup();
    });
  }

  if (name === "GeneralCompareContent") {
    const restoreState = (
      initialThreads: Record<string, string>[],
      pair: { first?: string; second?: string },
    ) => {
      const declarations = [
        "initialPair",
        "[model1ThreadId, setModel1ThreadId]",
        "[model2ThreadId, setModel2ThreadId]",
        "[threadsSettled, setThreadsSettled]",
        "[pairSaved, setPairSaved]",
        "restore",
        "[model1Selection, setModel1]",
        "[model2Selection, setModel2]",
        "[model1, model2]",
      ].map((name) =>
        find(
          component,
          (n) => ts.isVariableDeclaration(n) && n.name.getText(source) === name,
        ).getText(source),
      );
      return evaluate(
        `const ${declarations.join(", ")};
        (${effect.arguments[0].getText(source)})();
        return {model1ThreadId, model2ThreadId, threadsSettled, pairSaved, model1, model2};`,
        {
          initialThreads,
          resolveComparePaneThreadIds: () => pair,
          useState: (initial: unknown) => [
            typeof initial === "function" ? initial() : initial,
          ],
          useMemo: (compute: () => unknown) => compute(),
          loraModels: [{ id: "me/right-lora", exportType: "lora" }],
          modelIdsMatch: (a: string, b: string) => a === b,
          globalCheckpoint: "unsloth/loaded",
          globalGgufVariant: "Q8_0",
          globalIsDiffusion: true,
          busy: false,
          wasBusyRef: { current: false },
          listStoredChatThreads: () => assert.fail("initial history was already read"),
        },
      );
    };

    test("restores each pane's own thread and model from the initial history", () => {
      assert.deepEqual(
        restoreState(
          [
            {
              id: "left",
              modelId: "unsloth/left-GGUF",
              modelGgufVariant: "Q4_K_M",
            },
            { id: "right", modelId: "me/right-lora", modelGgufVariant: "Q6_K" },
          ],
          { first: "left", second: "right" },
        ),
        {
          model1ThreadId: "left",
          model2ThreadId: "right",
          threadsSettled: true,
          pairSaved: true,
          model1: { id: "unsloth/left-GGUF", isLora: false, ggufVariant: "Q4_K_M" },
          model2: { id: "me/right-lora", isLora: true, ggufVariant: "Q6_K" },
        },
      );
    });

    test("a saved pane with no recorded model asks for one", () => {
      const state = restoreState([{ id: "left" }, { id: "right" }], {
        first: "left",
        second: "right",
      });
      assert.equal(state.model1.id, "");
      assert.equal(state.model2.id, "");
    });

    test("a fresh comparison starts from the loaded model and an empty pane", () => {
      assert.deepEqual(restoreState([], {}), {
        model1ThreadId: undefined,
        model2ThreadId: undefined,
        threadsSettled: true,
        pairSaved: false,
        model1: {
          id: "unsloth/loaded",
          isLora: false,
          ggufVariant: "Q8_0",
          isDiffusion: true,
        },
        model2: { id: "", isLora: false },
      });
    });
  }
}

const LORA_A = "me/lora-a";
const LORA_B = "me/lora-b";

/** The page's own LoraCompareContent, mounted, with saved lists that answer when told to. */
async function openCompare(pairId = "pair") {
  const component = find(
    source,
    (n) => ts.isFunctionExpression(n) && n.name?.text === "LoraCompareContent",
  );
  const view = { pairId };
  const store = { params: { checkpoint: LORA_A }, localRunByThreadId: {} as Record<string, boolean> };
  const lists: { pairId: string; resolve: (threads: object[]) => void; reject: (error: Error) => void }[] = [];
  const useStore = Object.assign((select: (s: typeof store) => unknown) => select(store), {
    getState: () => store,
  });
  const tag = (name: string) => name;
  const Content = evaluate(`return (${component.getText(source)});`, {
    ...react,
    React: { createElement: (type: unknown, props: Props, ...children: unknown[]) => ({ type, props: { ...props, children }, key: props?.key }), Fragment: "Fragment" },
    registerComparePaneRunPreparer,
    useCompareReloadReadiness: () => () => {},
    useChatActive: () => true,
    useIsLoraCompare: () => true,
    useT: () => tag,
    translate: tag,
    useChatRuntimeStore: useStore,
    isExpectedBackgroundChatStorageError: () => true,
    modelIdsMatch: (a: string, b: string) => a === b,
    isExternalModelId: () => false,
    checkpointCompareClass: () => true,
    listStoredChatThreads: (query: { pairId: string }) =>
      new Promise((resolve, reject) => lists.push({ ...query, resolve, reject })),
    CompareShell: "CompareShell",
    SharedComposer: "SharedComposer",
    ComparePane: "ComparePane",
    ComparePaneThinking: "ComparePaneThinking",
  });
  const page = open(() => ({ type: Content, key: view.pairId, props: { pairId: view.pairId } }));
  await page.settle();
  const saved = (modelId: string) => [
    { id: "base", modelType: "base", modelId },
    { id: "lora", modelType: "lora", modelId },
  ];
  return {
    lists,
    answer: (pane = "lora", signal = new AbortController().signal) =>
      prepareComparePaneRun(view.pairId, pane, signal, async () => {}),
    load: (modelId: string) => {
      store.params = { checkpoint: modelId };
    },
    running: async (on: boolean) => {
      store.localRunByThreadId = on ? { base: true } : {};
      await page.settle();
    },
    listed: async (modelId?: string, list = lists.shift()!) => {
      list.resolve(modelId ? saved(modelId) : []);
      await page.settle();
    },
    unlisted: async () => {
      lists.shift()!.reject(new Error("offline"));
      await page.settle();
    },
    show: async (next: string) => {
      view.pairId = next;
      await page.settle();
    },
    sendBlocked: () => page.find("SharedComposer")[0].props.sendUnavailableReason,
    close: page.close,
  };
}
const LOADING = /chatCompare\.loadingHistory/;
const OTHER_LORA = /chatCompare\.loadLoraBeforeRunning/;

test("a side still answers while its comparison is listed again", async () => {
  const page = await openCompare();
  assert.equal(page.sendBlocked(), "chatCompare.loadingHistory");
  await assert.rejects(page.answer(), LOADING);
  await page.listed();
  await page.answer("base");

  await page.running(true);
  await page.running(false);
  assert.equal(page.lists.length, 1);
  await page.answer("lora");
  await page.running(true); // the started reply drops that list
  await page.answer("base");
  page.close();
});

test("a new comparison keeps its LoRA until a list names it", async () => {
  const page = await openCompare();
  await page.listed();
  await page.answer();
  await page.running(true);
  await page.running(false);
  page.load(LORA_B);
  await assert.rejects(page.answer(), OTHER_LORA);
  await page.listed(LORA_A);
  await assert.rejects(page.answer(), OTHER_LORA);
  page.load(LORA_A);
  await page.answer();
  page.close();
});

test("a list that fails does not refuse replies for ever", async () => {
  const page = await openCompare();
  await page.unlisted();
  assert.equal(page.sendBlocked(), undefined);
  await page.answer();

  await page.running(true);
  await page.running(false);
  await page.listed(LORA_A);
  await page.running(true);
  await page.running(false);
  await page.unlisted();
  await page.answer();
  page.load(LORA_B);
  await assert.rejects(page.answer(), OTHER_LORA);
  page.close();
});

test("each comparison waits for its own first list", async () => {
  const page = await openCompare("one");
  const first = page.lists.shift()!;
  await page.show("two");
  await page.listed(LORA_A, first);
  await assert.rejects(page.answer(), LOADING);
  await page.listed(LORA_B);
  await assert.rejects(page.answer(), OTHER_LORA);
  page.load(LORA_B);
  await page.answer();

  await page.show("one");
  await assert.rejects(page.answer(), LOADING);
  await page.listed(LORA_A);
  await assert.rejects(page.answer(), OTHER_LORA);
  page.load(LORA_A);
  await page.answer();
  page.close();
});

test("a LoRA changed in another window counts from the next list", async () => {
  const page = await openCompare();
  await page.listed(LORA_A);
  await page.answer();
  await page.running(true);
  await page.running(false);
  await page.listed(LORA_B);
  assert.equal(page.sendBlocked(), "chatCompare.loadLoraBeforeSending");
  await assert.rejects(page.answer(), OTHER_LORA);
  page.load(LORA_B);
  await page.answer();
  page.close();
});
