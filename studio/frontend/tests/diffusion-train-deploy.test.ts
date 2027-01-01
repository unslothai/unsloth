// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "./helpers/typescript.mjs";

import {
  diffusionDeployRequest,
  liveDeployRun,
  resolveDiffusionDeployBase,
  resolveDiffusionTrainingBase,
} from "../src/features/images/train/diffusion-train-deploy.ts";

import { toolForModel, toolForPicture } from "../src/features/images/workflows.ts";
import { readSrc, readSrcAsync } from "./helpers/kit.ts";
import { effect } from "./helpers/page-code.ts";

const klein = {
  name: "flux.2-klein",
  label: "FLUX.2 Klein",
  default_base: "black-forest-labs/FLUX.2-klein-base-4B",
  base_repos: [
    "black-forest-labs/FLUX.2-klein-base-4B",
    "black-forest-labs/FLUX.2-klein-base-9B",
  ],
  deploy_bases: {
    "black-forest-labs/FLUX.2-klein-base-4B":
      "black-forest-labs/FLUX.2-klein-4B",
    "black-forest-labs/FLUX.2-klein-base-9B":
      "black-forest-labs/FLUX.2-klein-9B",
    "unsloth/FLUX.2-klein-base-9B": "unsloth/FLUX.2-klein-9B",
  },
};

test("deploys each Klein base adapter on its matching distilled checkpoint", () => {
  assert.equal(
    resolveDiffusionDeployBase(klein, "black-forest-labs/FLUX.2-klein-base-4B"),
    "black-forest-labs/FLUX.2-klein-4B",
  );
  assert.equal(
    resolveDiffusionDeployBase(klein, "BLACK-FOREST-LABS/FLUX.2-KLEIN-BASE-9B"),
    "black-forest-labs/FLUX.2-klein-9B",
  );
  assert.equal(
    resolveDiffusionDeployBase(klein, "unsloth/FLUX.2-klein-base-9B"),
    "unsloth/FLUX.2-klein-9B",
  );
});

test("keeps custom bases and the legacy family-wide mapping working", () => {
  assert.equal(
    resolveDiffusionDeployBase(klein, "/models/custom-klein"),
    "/models/custom-klein",
  );
  assert.equal(
    resolveDiffusionDeployBase(
      {
        ...klein,
        base_repos: ["krea/Krea-2-Raw"],
        deploy_bases: {},
        deploy_base: "krea/Krea-2-Turbo",
      },
      "krea/Krea-2-Raw",
    ),
    "krea/Krea-2-Turbo",
  );
});

test("preselects the training base paired with a loaded distilled checkpoint", () => {
  assert.equal(
    resolveDiffusionTrainingBase(klein, "black-forest-labs/FLUX.2-klein-9B"),
    "black-forest-labs/FLUX.2-klein-base-9B",
  );
  assert.equal(
    resolveDiffusionTrainingBase(klein, "BLACK-FOREST-LABS/FLUX.2-KLEIN-4B"),
    "black-forest-labs/FLUX.2-klein-base-4B",
  );
});

test("returns null rather than inventing a base the backend would refuse", () => {
  assert.equal(resolveDiffusionTrainingBase(undefined, "black-forest-labs/FLUX.2-klein-9B"), null);
  assert.equal(resolveDiffusionTrainingBase(klein, ""), null);
  assert.equal(resolveDiffusionTrainingBase(klein, "krea/Krea-2-Turbo"), null);
  assert.equal(resolveDiffusionTrainingBase(klein, "unsloth/FLUX.2-klein-42B"), null);
});

test("a mirror-loaded checkpoint preselects the vendor base it copies", () => {
  assert.equal(
    resolveDiffusionTrainingBase(klein, "unsloth/FLUX.2-klein-9B"),
    "black-forest-labs/FLUX.2-klein-base-9B",
  );
  assert.equal(
    resolveDiffusionTrainingBase(klein, "UNSLOTH/FLUX.2-KLEIN-9B"),
    "black-forest-labs/FLUX.2-klein-base-9B",
  );
});

test("the Train panel preselect actually consults the pairing", async () => {
  const source = await readSrcAsync("features/images/train/diffusion-train-panel.tsx");
  const paired = source.indexOf("pairedTrainingBase ??");
  const first = source.indexOf("family.base_repos[0]");
  assert.ok(paired > 0, "the preselect no longer falls back to the paired training base");
  assert.ok(paired < first && first - paired < 40, "base_repos[0] is no longer the last resort");
  assert.match(source, /resolveDiffusionTrainingBase\(reportedFamily, loadedBaseRepo\)/);
});

// Mirrors the backend's family_train_infos for Qwen-Image-2.1.
const qwen21 = {
  name: "qwen-image-2.1",
  label: "Qwen-Image-2.1",
  default_base: "Qwen/Qwen-Image-2.1",
  base_repos: ["Qwen/Qwen-Image-2.1"],
  deploy_bases: {
    "Qwen/Qwen-Image-2.1": "Qwen/Qwen-Image-2.1-Turbo",
    "unsloth/Qwen-Image-2.1": "Qwen/Qwen-Image-2.1-Turbo",
  },
};

test("a Qwen-Image-2.1 adapter deploys on Turbo, and a loaded Turbo preselects 2.1", () => {
  assert.equal(
    resolveDiffusionDeployBase(qwen21, "Qwen/Qwen-Image-2.1"),
    "Qwen/Qwen-Image-2.1-Turbo",
  );
  assert.equal(
    resolveDiffusionDeployBase(qwen21, "unsloth/Qwen-Image-2.1"),
    "Qwen/Qwen-Image-2.1-Turbo",
  );
  assert.equal(
    resolveDiffusionTrainingBase(qwen21, "Qwen/Qwen-Image-2.1-Turbo"),
    "Qwen/Qwen-Image-2.1",
  );
  assert.equal(resolveDiffusionTrainingBase(qwen21, "Qwen/Qwen-Image-2.1"), null);
});

// Qwen-Image-2.1 int8 / fp8 builds refuse an adapter picked after the load.
test("Deploy to Create bakes the trained adapter into the load", async () => {
  const source = await readSrcAsync("features/images/images-page.tsx");
  const start = source.indexOf("const handleDeployAdapter = useCallback(");
  const deploy = source.slice(start, source.indexOf("const deployFromVideo", start));
  assert.match(deploy, /const deployLoras: LoraSpecInput\[\] = \[\{ id: stem, weight: 1 \}\];/);
  assert.match(
    deploy,
    /loadOrStage\(args\.baseRepo, \{ kind: "pipeline" \}, "hub", undefined, false, undefined, true, \{\s*\.\.\.currentLoadAdvanced\(args\.baseRepo\),\s*loras: deployLoras,\s*\}\)/,
  );
  // A load that never starts leaves the old model, so its selection is restored.
  assert.match(deploy, /if \(!started\) \{\s*if \(pendingDeploy\.current === deploy\) dropDeploy\(\);/);
  const stopped = source.slice(source.indexOf("onCancelled: () => {"));
  assert.match(stopped.slice(0, stopped.indexOf("setPlannedPrecisionOptions")), /dropDeploy\(\);/);
  const staged = source.slice(source.indexOf("const runStagedLoad = useCallback("));
  assert.match(staged.slice(0, staged.indexOf("const downloadOnlyPlans")), /if \(pendingDeploy\.current === deploy\) dropDeploy\(\);/);
});

type Lora = { id: string; weight: number };

function deployPage() {
  const source = readSrc("features/images/images-page.tsx");
  const tree = ts.createSourceFile("images-page.tsx", source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const callback = (name: string, scope: Record<string, unknown>) => {
    let text = "";
    const find = (node: ts.Node) => {
      if (ts.isVariableDeclaration(node) && node.name.getText(tree) === name
        && node.initializer && ts.isCallExpression(node.initializer)) {
        text = node.initializer.arguments[0].getText(tree);
      }
      ts.forEachChild(node, find);
    };
    find(tree);
    assert.ok(text, `${name} is no longer a callback of the Images page`);
    const { outputText } = ts.transpileModule("return " + text, { compilerOptions: { target: ts.ScriptTarget.ES2022 } });
    return new Function(...Object.keys(scope), outputText)(...Object.values(scope));
  };
  const own: Lora[] = [{ id: "own", weight: 1 }];
  const page = {
    loras: own,
    own,
    pendingDeploy: { current: null as { loraId: string } | null },
    answers: [] as ((started: boolean) => void)[],
    setLoras: (next: Lora[] | ((now: Lora[]) => Lora[])) => {
      page.loras = typeof next === "function" ? next(page.loras) : next;
    },
    workflow: "transform",
    prompts: { transform: "turn it into a sketch", create: "a boat" } as Record<string, string>,
    deploy: (name: string, trigger = "") =>
      callback("handleDeployAdapter", { ...scope, loras: page.loras })({ baseRepo: "u/base", family: "f", catalogPath: `/l/${name}.safetensors`, trigger }),
    pick: () => callback("beginPick", scope)(),
    drop: () => scope.dropDeploy(),
  };
  const noOp = () => {};
  const ref = () => ({ current: null });
  const scope = {
    pendingDeploy: page.pendingDeploy,
    setLoras: page.setLoras,
    dropDeploy: callback("dropDeploy", { pendingDeploy: page.pendingDeploy, setLoras: page.setLoras }),
    busy: null, toast: {}, pickGuard: { cancel: noOp }, pickToast: { dismissAll: noOp }, quantRevert: ref(), restoredRecipe: ref(),
    pendingRecalledGeneration: ref(), pendingStagedLoad: ref(), pendingLoadEntries: ref(), stagedLoadDeferred: ref(), stagedQuantRevert: ref(),
    pickSeq: { current: 0 }, quant: null, steps: 1, guidance: 1,
    useImageWorkflowStore: { getState: () => page },
    setWorkflow: (id: string) => { page.workflow = id; },
    replacePrompt: (id: string, text: string) => { page.prompts[id] = text; },
    leaveCloud: noOp, setPrompt: noOp, setPageMode: noOp, setPickInFlight: noOp, setQuant: noOp, dismissLoadAnyway: noOp,
    applyImageModelDefaults: noOp, revertPick: noOp, currentLoadAdvanced: () => ({}),
    loadOrStage: () => {
      scope.dropDeploy();
      return new Promise<boolean>((resolve) => page.answers.push(resolve));
    },
  };
  return page;
}

test("Deploy to Create opens Create, and the tool that was open last keeps its text", () => {
  for (const trigger of ["a red fox", ""]) {
    const page = deployPage();
    page.deploy("redprint", trigger);
    assert.equal(page.workflow, "create");
    assert.deepEqual(page.prompts, { transform: "turn it into a sketch", create: trigger || "a boat" });
    assert.deepEqual(page.loras, [{ id: "redprint", weight: 1 }]);
  }
});

test("the edit model that a deploy replaces does not take the page back to its own tool", () => {
  const editOnly = ["edit"];
  const opened = (over: Record<string, unknown>, now: string[] = editOnly) => {
    let tool = "create";
    effect("features/images/images-page.tsx", "toolForModel(workflow, supported", {
      workflow: tool, supported: editOnly, pageMode: "create", autoPicked: false, initImage: null,
      toolForModel, toolForPicture,
      pickInFlight: true,
      pendingDeploy: { current: { loraId: "a" } },
      useImageWorkflowStore: { getState: () => ({ supported: now }) },
      autoPickWorkflow: (next: string) => (tool = next),
      ...over,
    })();
    return tool;
  };
  assert.equal(opened({}), "create", "while the deployed model is on its way");
  assert.equal(opened({ pickInFlight: false, pendingDeploy: { current: null } }, ["create", "transform"]), "create", "as it arrives");
  assert.equal(opened({ pickInFlight: false, pendingDeploy: { current: null } }), "edit", "a deploy that did not start");
  assert.equal(opened({ pickInFlight: false }), "edit", "a deployed model that only edits");
});

test("a trained adapter leaves with the download of its model, and never reaches another pick", async () => {
  const picked = deployPage();
  picked.deploy("a");
  assert.deepEqual(picked.loras, [{ id: "a", weight: 1 }]);
  picked.pick();
  assert.equal(picked.pendingDeploy.current, null, "another model was picked while it downloads");
  assert.equal(picked.loras, picked.own);

  const twice = deployPage();
  twice.deploy("a");
  twice.deploy("b");
  assert.deepEqual([twice.loras[0].id, twice.pendingDeploy.current?.loraId], ["b", "b"]);
  twice.answers[0](false);
  await Promise.resolve();
  assert.equal(twice.loras[0].id, "b", "the first deploy ends without touching the second");
  twice.drop();
  assert.equal(twice.loras, twice.own, "stopped: the selection from before both");

  const changed = deployPage();
  changed.deploy("a");
  const recalled = [{ id: "recalled", weight: 1 }];
  changed.setLoras(recalled);
  changed.pick();
  assert.equal(changed.loras, recalled, "a selection made since stays");

  const refused = deployPage();
  refused.deploy("a");
  refused.answers[0](false);
  await new Promise((resolve) => setTimeout(resolve));
  assert.deepEqual([refused.loras, refused.pendingDeploy.current], [refused.own, null]);
});

// Mirrors family_train_infos; the adapter deploys on Klein, a different family.
const flux3 = {
  name: "flux.3-klein-base",
  label: "FLUX.3 Klein Base",
  default_base: "black-forest-labs/flux-3-image-klein-base",
  base_repos: ["black-forest-labs/flux-3-image-klein-base"],
  deploy_bases: {
    "black-forest-labs/flux-3-image-klein-base": "black-forest-labs/flux-3-image-klein",
    "unsloth/flux-3-image-klein-base-FP8": "unsloth/flux-3-image-klein-FP8",
  },
  lora_families: ["flux.3-klein-base", "flux.3-klein"],
};

test("a FLUX.3 Klein Base adapter deploys on Klein, and a loaded Klein preselects the base", () => {
  assert.equal(
    resolveDiffusionDeployBase(flux3, "black-forest-labs/flux-3-image-klein-base"),
    "black-forest-labs/flux-3-image-klein",
  );
  assert.equal(
    resolveDiffusionDeployBase(flux3, "unsloth/flux-3-image-klein-base-FP8"),
    "unsloth/flux-3-image-klein-FP8",
  );
  assert.equal(
    resolveDiffusionTrainingBase(flux3, "black-forest-labs/flux-3-image-klein"),
    "black-forest-labs/flux-3-image-klein-base",
  );
});

test("Deploy to Create keeps an adapter on every family it was published for", async () => {
  const run = {
    base_model: "black-forest-labs/flux-3-image-klein-base",
    family: "flux.3-klein-base",
    catalog_path: "/loras/style.safetensors",
  };
  assert.deepEqual(diffusionDeployRequest([flux3], run)?.families, flux3.lora_families);
  assert.deepEqual(diffusionDeployRequest([], run)?.families, ["flux.3-klein-base"]);
  const page = await readSrcAsync("features/images/images-page.tsx");
  assert.match(page, /families: args\.families\?\.length \? args\.families : \[args\.family\]/);
  assert.match(page, /deploy\.families\.includes\(fam\)/);
  assert.doesNotMatch(page, /deploy\.family === fam/);
});

const finishedRun = {
  base_model: "black-forest-labs/FLUX.2-klein-base-4B",
  family: "flux.2-klein",
  catalog_path: "/loras/mystyle.safetensors",
};
const form = { baseModel: "black-forest-labs/FLUX.1-dev", family: "flux.1", trigger: "" };

test("Deploy on a finished run uses the trigger it was trained on, not the form's", () => {
  const record = { ...finishedRun, instance_prompt: "a photo in mystyle" };
  for (const trigger of ["", "a photo in otherstyle"]) {
    const live = liveDeployRun(finishedRun, record, { ...form, trigger });
    assert.equal(diffusionDeployRequest([klein], live)?.trigger, "a photo in mystyle");
  }
  assert.deepEqual(
    diffusionDeployRequest([klein], liveDeployRun(finishedRun, record, form)),
    diffusionDeployRequest([klein], record),
  );
  const captioned = liveDeployRun(finishedRun, { ...finishedRun, instance_prompt: null }, {
    ...form,
    trigger: "a photo in otherstyle",
  });
  assert.equal(diffusionDeployRequest([klein], captioned)?.trigger, "");
});

test("Deploy on a finished run uses the job's trigger before the run record is available", () => {
  const status = { ...finishedRun, instance_prompt: "trained-style" };
  for (const trigger of ["", "new-style"]) {
    const live = liveDeployRun(status, null, { ...form, trigger });
    assert.equal(diffusionDeployRequest([klein], live)?.trigger, "trained-style");
  }
  const captioned = liveDeployRun({ ...finishedRun, instance_prompt: null }, null, {
    ...form,
    trigger: "new-style",
  });
  assert.equal(diffusionDeployRequest([klein], captioned)?.trigger, "");
});

test("Deploy on an older backend without the status trigger falls back to the form", () => {
  const live = liveDeployRun(
    { catalog_path: finishedRun.catalog_path },
    null,
    { ...form, trigger: " a photo in mystyle " },
  );
  assert.deepEqual(diffusionDeployRequest([klein], live), {
    baseRepo: "black-forest-labs/FLUX.1-dev",
    family: "flux.1",
    families: ["flux.1"],
    catalogPath: finishedRun.catalog_path,
    trigger: "a photo in mystyle",
  });
  assert.equal(diffusionDeployRequest([klein], { ...finishedRun, base_model: "" }), null);
});

test("both Deploy buttons build the request from a run record", async () => {
  const panel = await readSrcAsync("features/images/train/diffusion-train-panel.tsx");
  assert.match(panel, /liveDeployRun\(status, liveRunSummary, \{/);
  assert.equal((panel.match(/diffusionDeployRequest\(/g) ?? []).length, 1);
  assert.doesNotMatch(panel, /trigger: instancePrompt\.trim\(\)/);
  assert.doesNotMatch(panel, /trigger: viewRun\.instance_prompt/);
});
