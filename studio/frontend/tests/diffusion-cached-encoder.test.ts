// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  canChooseImageEncoder,
  isInt8EncoderUpgrade,
} from "../src/lib/diffusion-pipeline-load-target.ts";

test("only a verified Auto selection offers the encoder choice", () => {
  const plan = { reused_text_encoder: "fp8" } as const;
  assert.equal(canChooseImageEncoder(plan), true);
  assert.equal(canChooseImageEncoder({}), false);
  assert.equal(canChooseImageEncoder({ reused_text_encoder: null }), false);
  assert.equal(canChooseImageEncoder({ ...plan, plan_failed: true }), false);
  assert.equal(
    canChooseImageEncoder({ ...plan, incompatible_reason: "Unsupported" }),
    false,
  );
});

test("an explicit upgrade must stage the actual INT8 encoder in a complete plan", () => {
  const entry = {
    files: ["Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors"],
    bytes: 9349769248,
  };
  assert.equal(isInt8EncoderUpgrade({}, [entry]), true);
  assert.equal(isInt8EncoderUpgrade({}, []), false);
  assert.equal(isInt8EncoderUpgrade({}, [{ ...entry, bytes: 0 }]), false);
  assert.equal(
    isInt8EncoderUpgrade({}, [entry, { files: ["vae.safetensors"], bytes: 0 }]),
    false,
  );
  assert.equal(isInt8EncoderUpgrade({ plan_failed: true }, [entry]), false);
  assert.equal(
    isInt8EncoderUpgrade({ incompatible_reason: "Unsupported" }, [entry]),
    false,
  );
  assert.equal(
    isInt8EncoderUpgrade({ reused_text_encoder: "fp8" }, [entry]),
    false,
  );
  for (const name of [
    "text_encoder-FP8.safetensors",
    "Qwen-Image-2.1-INT8.safetensors",
    "text_encoder/model.safetensors",
  ]) {
    assert.equal(
      isInt8EncoderUpgrade({}, [{ files: [name], bytes: 100 }]),
      false,
    );
  }
});
