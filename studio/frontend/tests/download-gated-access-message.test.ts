// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test, { after } from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

register("./helpers/download-lifecycle-resolver.mjs", import.meta.url);

installLocalStorageFake();
Object.assign(globalThis.window, {
  location: { protocol: "http:", pathname: "/hub" },
  setTimeout: () => 0,
  clearTimeout: () => {},
});

const originalFetch = globalThis.fetch;
globalThis.fetch = (async () =>
  Response.json({}, { status: 200 })) as typeof fetch;
after(() => {
  globalThis.fetch = originalFetch;
});

const { getState, jobKeyOf, putJob, removeJob } = await import(
  "../src/features/hub/download-manager/download-manager-state.ts"
);
const { finalize } = await import(
  "../src/features/hub/download-manager/poll-loop.ts"
);
const { normalizeDownloadError, pollAccessErrorMessage } = await import(
  "../src/features/hub/download-manager/download-api-adapter.ts"
);

const TOKEN_ADVICE =
  "Couldn't access this Hugging Face repo with the token used for this download. Update the HF token and restart the download, or delete the partial download if you no longer need it.";

// Texts as huggingface_hub 1.33.0 raises them and the download worker reports them.
function gatedError(status: 401 | 403, url: string, serverMessage: string) {
  return `GatedRepoError: ${status} Client Error. (Request ID: Root=1-6b1b28ee-555358ac2fc2ef20268235cd)\n\nCannot access gated repo for url ${url}.\n${serverMessage}`;
}
const MODEL_URL =
  "https://huggingface.co/meta-llama/Llama-3.2-1B/resolve/4e20de362430cd3b72f300e6b0f18e50e7166e08/config.json";
const NO_TOKEN = `Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.\n${gatedError(
  401,
  MODEL_URL,
  "Access to model meta-llama/Llama-3.2-1B is restricted. You must have access to it and be authenticated to access it. Please log in.",
)}`;
const NOT_LISTED = gatedError(
  403,
  MODEL_URL,
  "Access to model meta-llama/Llama-3.2-1B is restricted and you are not in the authorized list. Visit https://huggingface.co/meta-llama/Llama-3.2-1B to ask for access.",
);
const PENDING = gatedError(
  403,
  MODEL_URL,
  "Your request to access model meta-llama/Llama-3.2-1B is awaiting a review from the repo authors.",
);
const FINE_GRAINED_TOKEN = gatedError(
  403,
  MODEL_URL,
  "Please enable access to public gated repositories in your fine-grained token settings to view this repository.",
);
const DATASET_NO_TOKEN = gatedError(
  401,
  "https://huggingface.co/datasets/ILSVRC/imagenet-1k/resolve/main/README.md",
  "Access to dataset ILSVRC/imagenet-1k is restricted. You must have access to it and be authenticated to access it. Please log in.",
);
const REPO_NOT_FOUND =
  "RepositoryNotFoundError: 401 Client Error. (Request ID: Root=1-6b1b28ee-555358ac2fc2ef20268235cd)\n\nRepository Not Found for url: https://huggingface.co/api/models/acme/private-model/revision/main.\nPlease make sure you specified the correct `repo_id` and `repo_type`.\nIf you are trying to access a private or gated repo, make sure you are authenticated and your token has the required permissions.\nFor more details, see https://huggingface.co/docs/huggingface_hub/authentication";

function failedJobError(
  kind: "model" | "dataset",
  repoId: string,
  error: string,
) {
  const key = jobKeyOf(kind, repoId, null);
  putJob({
    key,
    kind,
    repoId,
    variant: null,
    state: "running",
    downloadedBytes: 0,
    completedBytes: 0,
    completeOnDisk: false,
    expectedBytes: 4096,
    fraction: 0,
    bytesPerSec: 0,
    etaSeconds: 0,
    error: null,
    startedAt: 1,
  } as never);
  finalize(key, "error", { error });
  const shown = getState().jobs[key]?.error;
  removeJob(key);
  return shown;
}

test("a gated model downloaded without a token says to request access and add a token", () => {
  assert.equal(
    failedJobError("model", "meta-llama/Llama-3.2-1B", NO_TOKEN),
    "meta-llama/Llama-3.2-1B is gated. Request access at https://huggingface.co/meta-llama/Llama-3.2-1B, then add a Hugging Face token in Settings and retry the download.",
  );
});

test("a gated model whose account is not on the access list says to request access", () => {
  assert.equal(
    failedJobError("model", "meta-llama/Llama-3.2-1B", NOT_LISTED),
    "meta-llama/Llama-3.2-1B is gated and this Hugging Face account is not on its access list. Request access at https://huggingface.co/meta-llama/Llama-3.2-1B, then retry the download.",
  );
});

test("a gated model with a pending access request says to wait for approval", () => {
  assert.equal(
    failedJobError("model", "meta-llama/Llama-3.2-1B", PENDING),
    "The access request for meta-llama/Llama-3.2-1B is still awaiting review by its authors on Hugging Face. Retry the download once it is approved.",
  );
});

test("a gated dataset links to its dataset page", () => {
  assert.equal(
    failedJobError("dataset", "ILSVRC/imagenet-1k", DATASET_NO_TOKEN),
    "ILSVRC/imagenet-1k is gated. Request access at https://huggingface.co/datasets/ILSVRC/imagenet-1k, then add a Hugging Face token in Settings and retry the download.",
  );
});

test("a failed poll and a failed start give the same gated advice as a failed job", () => {
  const expected = failedJobError(
    "model",
    "meta-llama/Llama-3.2-1B",
    NOT_LISTED,
  );
  assert.equal(pollAccessErrorMessage(NOT_LISTED), expected);
  assert.equal(normalizeDownloadError(new Error(NOT_LISTED)), expected);
  assert.equal(normalizeDownloadError(NOT_LISTED), expected);
});

test("a gated error normalized by a failed start or poll keeps its advice in the job", () => {
  for (const raw of [NO_TOKEN, NOT_LISTED, PENDING, DATASET_NO_TOKEN]) {
    const expected = failedJobError("model", "Org/Repo", raw);
    assert.equal(
      failedJobError(
        "model",
        "Org/Repo",
        normalizeDownloadError(new Error(raw)),
      ),
      expected,
    );
    assert.equal(
      failedJobError("model", "Org/Repo", pollAccessErrorMessage(raw) ?? ""),
      expected,
    );
  }
});

test("a token that cannot read gated repos keeps the token advice", () => {
  assert.equal(
    failedJobError("model", "meta-llama/Llama-3.2-1B", FINE_GRAINED_TOKEN),
    TOKEN_ADVICE,
  );
});

test("a private or missing repo keeps the token advice", () => {
  assert.equal(
    failedJobError("model", "acme/private-model", REPO_NOT_FOUND),
    TOKEN_ADVICE,
  );
  assert.equal(
    normalizeDownloadError(new Error("403 Forbidden")),
    TOKEN_ADVICE,
  );
  assert.equal(
    normalizeDownloadError(new Error("401 Unauthorized")),
    TOKEN_ADVICE,
  );
});

test("an error that is not about access is shown as it came", () => {
  assert.equal(
    failedJobError("model", "Org/Repo", "Connection reset"),
    "Connection reset",
  );
  assert.equal(pollAccessErrorMessage("Connection reset"), null);
});
