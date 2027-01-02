// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { recommendedQuantByGroup } from "../src/features/model-picker/components/model-selector/variant-order.ts";
import {
  ggufQuantChipLabel,
  ggufQuantDetailLabel,
  ggufVariantPickerLabel,
  groupGgufVariantsForPicker,
  h3PickerHasOnlyPrunedBuilds,
  h3TaskOfFile,
  preferredGgufVariantByGroup,
  quantDisplayCase,
} from "../src/features/model-picker/components/model-selector/variant-presentation.ts";

const GGUF_SUFFIX = /\.gguf$/i;

const variant = (filename: string, size: number) => ({
  filename,
  quant: filename.replace(GGUF_SUFFIX, ""),
  display_label: filename.includes("ref2va")
    ? "References · Q4_K · Pruned"
    : "Text & frames · Q4_K · Pruned",
  size_bytes: size,
});

test("MiniMax H3 variants are grouped by generation workflow", () => {
  const textQ8 = variant("minimax_h3_fl2va_pruned-Q8_0.gguf", 20);
  const referenceQ8 = variant("minimax_h3_ref2va_pruned-Q8_0.gguf", 19);
  const textQ4 = variant("minimax_h3_fl2va_pruned-Q4_K.gguf", 11);
  const referenceQ4 = variant("minimax_h3_ref2va_pruned-Q4_K.gguf", 10);

  const groups = groupGgufVariantsForPicker([
    textQ8,
    referenceQ8,
    textQ4,
    referenceQ4,
  ]);

  assert.deepEqual(
    groups.map(({ key, title, description, variants }) => ({
      key,
      title,
      description,
      files: variants.map((entry) => entry.filename),
    })),
    [
      {
        key: "text-frames",
        title: "Text / first and last frames",
        description:
          "Generate from a prompt, optionally using first and last frame images.",
        files: [textQ8.filename, textQ4.filename],
      },
      {
        key: "reference-media",
        title: "Reference media",
        description: "Add a reference picture or video. Sound is optional.",
        files: [referenceQ8.filename, referenceQ4.filename],
      },
    ],
  );
});

test("MiniMax H3 rows show only their quantization", () => {
  const pruned = variant("minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf", 9);
  const full = variant("minimax_h3_ref2va-Q4_K_M.gguf", 11);

  assert.equal(
    ggufVariantPickerLabel(pruned, {
      h3Grouped: true,
      hideH3PrunedBuild: true,
    }),
    "UD-Q3_K_XL",
  );
  assert.equal(
    ggufVariantPickerLabel(full, {
      h3Grouped: true,
      hideH3PrunedBuild: true,
    }),
    "Q4_K_M · Full",
  );
});

test("MiniMax H3 files named the way other publishers do are read alike", () => {
  const names = {
    "MiniMax-H3-FL2VA-Pruned-Q4_K_M.gguf": ["fl2va", "Q4_K_M · Pruned"],
    "minimax-h3-ref2va-Q8_0.gguf": ["ref2va", "Q8_0 · Full"],
    "Name-MiniMax-H3-Ref2VA-Pruned-Q6_K.gguf": ["ref2va", "Q6_K · Pruned"],
    "minimax_h3_ref2va_pruned-Q4_K.gguf": ["ref2va", "Q4_K · Pruned"],
  };
  for (const [name, [task, label]] of Object.entries(names)) {
    assert.equal(h3TaskOfFile(name), task);
    assert.equal(
      ggufVariantPickerLabel(variant(name, 9), {
        h3Grouped: true,
        hideH3PrunedBuild: false,
      }),
      label,
    );
  }
  assert.equal(
    h3TaskOfFile("MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-FL2VA-Q4_K_M.gguf"),
    undefined,
  );
  assert.equal(h3TaskOfFile("MiniMax-H3-FL2VA-Ref2VA-merged-Q4_0.gguf"), undefined);
});

test("MiniMax H3 rows omit shard suffixes from quantization labels", () => {
  const sharded = variant(
    "minimax_h3_ref2va_pruned-Q4_K_M-00001-of-00002.gguf",
    11,
  );

  assert.equal(
    ggufVariantPickerLabel(sharded, {
      h3Grouped: true,
      hideH3PrunedBuild: true,
    }),
    "Q4_K_M",
  );
  assert.equal(
    groupGgufVariantsForPicker([sharded])[0]?.key,
    "reference-media",
  );
});

test("Pruned is hidden only when every visible H3 build is pruned", () => {
  const textPruned = variant("minimax_h3_fl2va_pruned-Q4_K_M.gguf", 11);
  const referencePruned = variant("minimax_h3_ref2va_pruned-Q4_K_M.gguf", 10);
  const full = variant("minimax_h3_ref2va-Q4_K_M.gguf", 18);

  assert.equal(
    h3PickerHasOnlyPrunedBuilds([textPruned, referencePruned]),
    true,
  );
  assert.equal(h3PickerHasOnlyPrunedBuilds([textPruned, full]), false);
  assert.equal(
    ggufVariantPickerLabel(textPruned, { h3Grouped: true }),
    "Q4_K_M · Pruned",
  );
});

test("generic and mixed repositories retain their existing presentation", () => {
  const generic = {
    filename: "model-Q4_K_M.gguf",
    quant: "Q4_K_M",
    display_label: "Q4_K_M · distilled",
    size_bytes: 4,
  };
  const h3 = variant("minimax_h3_fl2va_pruned-Q4_K.gguf", 11);

  assert.equal(ggufVariantPickerLabel(generic), "Q4_K_M · distilled");
  assert.deepEqual(groupGgufVariantsForPicker([h3, generic]), [
    {
      key: "quantizations",
      title: null,
      description: null,
      variants: [h3, generic],
    },
  ]);
});

test("each workflow prefers the file the server marked for its task", () => {
  const text = variant("minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf", 9_559);
  const referenceQ3 = {
    ...variant("minimax_h3_ref2va_pruned-Q3_K.gguf", 8_716),
    task_default: true,
  };
  const referenceQ4 = variant("minimax_h3_ref2va_pruned-Q4_K.gguf", 11_381);
  const groups = groupGgufVariantsForPicker([referenceQ4, text, referenceQ3]);

  const preferred = preferredGgufVariantByGroup(groups, text.quant);

  assert.equal(preferred.get("text-frames"), text);
  assert.equal(preferred.get("reference-media"), referenceQ3);
});

test("plain Q2_K of MiniMax-H3 is never marked, and its group says why", () => {
  const files = ["Q2_K", "UD-Q2_K_XL", "Q3_K", "Q4_K"].flatMap((quant, step) =>
    ["fl2va", "ref2va"]
      .filter((task) => task === "fl2va" || quant !== "UD-Q2_K_XL")
      .map((task) => ({
        ...variant(`minimax_h3_${task}_pruned-${quant}.gguf`, (7 + step) * 1e9),
        task_default: quant === "Q3_K",
      })),
  );
  const marked = (variants: typeof files, fits: "fits" | "oom", anyBudget = true) =>
    recommendedQuantByGroup(groupGgufVariantsForPicker(variants), null, {
      fitOf: () => fits,
      anyBudget,
      budgetKnown: anyBudget,
      cardGb: 0,
    });
  assert.equal(marked(files, "oom").get("reference-media"), "minimax_h3_ref2va_pruned-Q3_K");
  assert.equal(marked(files, "oom").get("text-frames"), "minimax_h3_fl2va_pruned-UD-Q2_K_XL");
  const onDisk = files.map((entry) => ({ ...entry, task_default: entry.quant.endsWith("-Q2_K") }));
  for (const known of [true, false]) {
    for (const quant of marked(onDisk, "fits", known).values()) assert.doesNotMatch(quant, /-Q2_K$/);
  }
  assert.equal(marked(files.slice(0, 2), "oom").size, 0);
  const notes = (variants: typeof files) => groupGgufVariantsForPicker(variants).map((group) => /Q2_K gives/.test(group.description ?? ""));
  assert.deepEqual(notes(files), [true, true]);
  assert.deepEqual(notes(files.slice(2)), [false, false]);
});

test("an H3 quant chip is the quant alone, because the column is capped", () => {
  // The column fits UD-Q4_K_XL and no more.
  assert.equal(ggufQuantChipLabel("minimax_h3_fl2va_pruned-Q4_K_M"), "Q4_K_M");
  assert.equal(
    ggufQuantChipLabel("minimax_h3_ref2va-UD-Q3_K_XL"),
    "UD-Q3_K_XL",
  );
  assert.equal(
    ggufQuantChipLabel("minimax_h3_ref2va_pruned-Q4_K_M.gguf"),
    "Q4_K_M",
  );
  assert.equal(
    ggufQuantChipLabel("minimax_h3_fl2va_pruned-Q4_K_M-00001-of-00002"),
    "Q4_K_M",
  );
});

test("the tooltip keeps the workflow the chip has no room for", () => {
  assert.equal(
    ggufQuantDetailLabel("minimax_h3_fl2va_pruned-Q4_K_M"),
    "Text & frames · Q4_K_M · Pruned",
  );
  assert.equal(
    ggufQuantDetailLabel("minimax_h3_ref2va-UD-Q3_K_XL"),
    "References · UD-Q3_K_XL · Full",
  );
});

test("an ordinary quant key is left exactly as it is", () => {
  for (const label of [ggufQuantChipLabel, ggufQuantDetailLabel]) {
    assert.equal(label("Q4_K_M"), "Q4_K_M");
    assert.equal(label("UD-Q2_K_XL"), "UD-Q2_K_XL");
    assert.equal(label("distilled-1.1/Q4_K_M"), "distilled-1.1/Q4_K_M");
    assert.equal(
      label("qwen3vl_32b_minimax_h3-Q4_K_M"),
      "qwen3vl_32b_minimax_h3-Q4_K_M",
    );
  }
});

test("the picker label is unchanged by the key-shaped parse", () => {
  const pruned = variant("minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf", 9);
  assert.equal(
    ggufVariantPickerLabel(pruned, {
      h3Grouped: true,
      hideH3PrunedBuild: true,
    }),
    "UD-Q3_K_XL",
  );
  assert.equal(groupGgufVariantsForPicker([pruned])[0]?.key, "text-frames");
});

test("a lowercase quant key displays in quant case, but the key stays raw", () => {
  assert.equal(ggufQuantChipLabel("bf16"), "BF16");
  assert.equal(ggufQuantChipLabel("q8_0"), "Q8_0");
  assert.equal(ggufQuantChipLabel("ud-q4_k_xl"), "UD-Q4_K_XL");
  assert.equal(ggufQuantChipLabel("sub/f16"), "sub/F16");
  assert.equal(quantDisplayCase("iq2_xxs"), "IQ2_XXS");
  // Not a quant token: left as it is.
  assert.equal(quantDisplayCase("distilled"), "distilled");
  assert.equal(quantDisplayCase("model-bf16"), "model-bf16");
  const raw = { filename: "model-bf16.gguf", quant: "bf16", size_bytes: 1 };
  assert.equal(ggufVariantPickerLabel(raw), "BF16");
  assert.equal(raw.quant, "bf16");
  assert.equal(ggufQuantDetailLabel("bf16"), "bf16");
  assert.equal(
    ggufVariantPickerLabel({ ...raw, display_label: "bf16 · full" }),
    "bf16 · full",
  );
});

test("a key naming no quant shows as GGUF, not its clipped file stem (#21197)", () => {
  assert.equal(ggufQuantChipLabel("PaddleOCR-VL-1.8-GGUF"), "GGUF");
  assert.equal(ggufQuantChipLabel("distilled/model"), "GGUF");
  assert.equal(ggufQuantChipLabel("Qwen3-4B-Instruct"), "GGUF");
  assert.equal(
    ggufQuantChipLabel("paddleocr-vl-1.8-f16"),
    "paddleocr-vl-1.8-f16",
  );
  assert.equal(ggufQuantChipLabel("MXFP4_MOE"), "MXFP4_MOE");
  assert.equal(ggufQuantChipLabel("TQ1_0"), "TQ1_0");
  assert.equal(ggufQuantChipLabel("IQ4_XS-3.53bpw"), "IQ4_XS-3.53bpw");
  assert.equal(
    ggufQuantDetailLabel("PaddleOCR-VL-1.8-GGUF"),
    "PaddleOCR-VL-1.8-GGUF",
  );
});
