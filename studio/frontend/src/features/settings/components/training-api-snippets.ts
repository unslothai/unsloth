// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TrainingStartRequest } from "@/features/training/types/api";
import type { TrainingApiRequest } from "../stores/settings-dialog-store";
import { psSingle, shSingle } from "./agent-command.ts";
import type { AudioApiLang, AudioApiOs } from "./audio-api-snippets";

export const TRAINING_API_PLACEHOLDER_MODEL = "unsloth/Qwen3-0.6B";
export const TRAINING_API_DEFAULT_DATASET = "train.jsonl";

export interface TrainingApiSnippetInput {
  base: string;
  apiKey: string;
  lang: AudioApiLang;
  os: AudioApiOs;
}

const LORA = "LoRA/QLoRA";

/**
 * Route per request field, exhaustive so a new field fails typecheck until placed: openai maps to
 * OpenAI job fields, extra to Studio settings, derived follows another field, host stays out
 * (secrets, this machine's paths and caches, offload, eval, logging, Hub or S3 data, resume).
 */
export const TRAINING_FIELD_ROUTE: Record<keyof TrainingStartRequest, "openai" | "extra" | "derived" | "host"> = {
  model_name: "openai",
  project_name: "openai",
  num_epochs: "openai",
  batch_size: "openai",
  random_seed: "openai",
  local_datasets: "openai",
  learning_rate: "extra",
  max_steps: "extra",
  training_type: "extra",
  load_in_4bit: "extra",
  max_seq_length: "extra",
  vision_image_size: "extra",
  trust_remote_code: "extra",
  dataset_slice_start: "extra",
  dataset_slice_end: "extra",
  format_type: "extra",
  custom_format_mapping: "extra",
  embedding_learning_rate: "extra",
  gradient_accumulation_steps: "extra",
  warmup_steps: "extra",
  warmup_ratio: "extra",
  save_steps: "extra",
  save_total_limit: "extra",
  weight_decay: "extra",
  max_grad_norm: "extra",
  max_grad_value: "extra",
  packing: "extra",
  optim: "extra",
  lr_scheduler_type: "extra",
  lora_r: "extra",
  lora_alpha: "extra",
  lora_dropout: "extra",
  target_modules: "extra",
  gradient_checkpointing: "extra",
  gguf_int8_base: "extra",
  lora_base_precision: "extra",
  qat_scheme: "extra",
  qat_distill: "extra",
  full_finetuning_precision: "extra",
  offload_optimizer_state: "extra",
  async_checkpoint: "extra",
  use_rslora: "extra",
  use_loftq: "extra",
  use_dora: "extra",
  use_pissa: "extra",
  loraplus_lr_ratio: "extra",
  train_on_completions: "extra",
  finetune_vision_layers: "extra",
  finetune_language_layers: "extra",
  finetune_attention_modules: "extra",
  finetune_mlp_modules: "extra",
  is_dataset_image: "extra",
  is_dataset_audio: "extra",
  is_embedding: "extra",
  is_decision: "extra",
  model_subfolder: "extra",
  grpo: "extra",
  preference: "extra",
  use_lora: "derived",
  actual_model_repo_id: "host",
  hf_token: "host",
  model_known_cached: "host",
  model_local_path: "host",
  model_format: "host",
  model_snapshot_path: "host",
  approved_remote_code_fingerprint: "host",
  hf_dataset: "host",
  dataset_known_cached: "host",
  dataset_local_path: "host",
  dataset_snapshot_path: "host",
  subset: "host",
  train_split: "host",
  eval_split: "host",
  dataset_streaming: "host",
  local_eval_datasets: "host",
  s3_config: "host",
  eval_steps: "host",
  early_stopping_patience: "host",
  offload_layers: "host",
  offload_vram_gb: "host",
  offload_vram_gb_per_device: "host",
  offload_expert_lora_lower_rank: "host",
  // This machine's GPUs.
  parallel_mode: "host",
  parallel_spec: "host",
  fsdp2_row_sharded_embedding: "host",
  gpu_ids: "host",
  prefetch_depth: "host",
  enable_wandb: "host",
  wandb_token: "host",
  wandb_project: "host",
  enable_tensorboard: "host",
  tensorboard_dir: "host",
  resume_from_checkpoint: "host",
  drafter: "host",
};

/** Extras sent only where they differ from the route's defaults (null = sent whenever set). */
const EXTRA_DEFAULTS = {
  "vision_image_size": null,
  "trust_remote_code": false,
  "dataset_slice_start": null,
  "dataset_slice_end": null,
  "embedding_learning_rate": null,
  "save_steps": 100,
  "save_total_limit": 2,
  "gradient_checkpointing": "",
  "gguf_int8_base": "auto",
  "lora_base_precision": "default",
  "qat_scheme": null,
  "qat_distill": null,
  "full_finetuning_precision": "default",
  "offload_optimizer_state": false,
  "async_checkpoint": false,
  "max_grad_norm": null,
  "max_grad_value": null,
  "model_subfolder": null,
  "grpo": null,
  "preference": null,
  "is_dataset_image": false,
  "is_dataset_audio": false,
  "is_embedding": false,
  "is_decision": false,
  "finetune_vision_layers": false,
  "finetune_language_layers": true,
  "finetune_attention_modules": true,
  "finetune_mlp_modules": true,
} as const;

/**
 * The "extra" fields of `TRAINING_FIELD_ROUTE`, as the Studio settings a fine-tuning job takes beyond
 * the OpenAI fields.
 */
function trainingExtras(payload: TrainingStartRequest): Record<string, unknown> {
  const extras: Record<string, unknown> = {
    "learning_rate": payload.learning_rate,
  };
  if (payload.max_steps != null && payload.max_steps > 0) {
    extras.max_steps = payload.max_steps;
  }
  const lora = payload.training_type === LORA;
  if (!lora) extras.training_type = payload.training_type;
  extras.load_in_4bit = payload.load_in_4bit;
  extras.max_seq_length = payload.max_seq_length;
  extras.gradient_accumulation_steps = payload.gradient_accumulation_steps;
  if (payload.warmup_steps != null) {
    extras.warmup_steps = payload.warmup_steps;
  } else if (payload.warmup_ratio != null) {
    extras.warmup_ratio = payload.warmup_ratio;
  }
  extras.weight_decay = payload.weight_decay;
  extras.optim = payload.optim;
  extras.lr_scheduler_type = payload.lr_scheduler_type;
  extras.packing = payload.packing;
  if (payload.use_lora) {
    extras.lora_r = payload.lora_r;
    extras.lora_alpha = payload.lora_alpha;
    extras.lora_dropout = payload.lora_dropout;
    if (payload.target_modules.length > 0) {
      extras.target_modules = [...payload.target_modules];
    }
    for (const flag of [
      "use_rslora",
      "use_dora",
      "use_loftq",
      "use_pissa",
    ] as const) {
      if (payload[flag]) extras[flag] = true;
    }
    if (payload.loraplus_lr_ratio != null) {
      extras.loraplus_lr_ratio = payload.loraplus_lr_ratio;
    }
  }
  for (const [key, fallback] of Object.entries(EXTRA_DEFAULTS)) {
    const value = payload[key as keyof typeof EXTRA_DEFAULTS];
    if (value != null && value !== "" && value !== fallback) extras[key] = value;
  }
  extras.train_on_completions = payload.train_on_completions;
  if (payload.format_type && payload.format_type !== "auto") {
    extras.format_type = payload.format_type;
  }
  if (
    payload.custom_format_mapping &&
    Object.keys(payload.custom_format_mapping).length > 0
  ) {
    extras.custom_format_mapping = payload.custom_format_mapping;
  }
  return extras;
}

/** `payload` is what Start would send; `datasetName` the uploaded file's display name. */
export function trainingApiRequestFromPayload(
  payload: TrainingStartRequest,
  datasetName: string | null,
): TrainingApiRequest {
  return {
    model: payload.model_name || null,
    datasetName: payload.local_datasets.length > 0 ? datasetName : null,
    datasetFromHub:
      payload.local_datasets.length === 0 && (Boolean(payload.hf_dataset) || payload.s3_config != null),
    nEpochs: payload.num_epochs,
    batchSize: payload.batch_size,
    seed: payload.random_seed,
    suffix: payload.project_name?.trim() || null,
    extras: trainingExtras(payload),
  };
}

export const EXAMPLE_TRAINING_API_REQUEST: TrainingApiRequest = {
  model: null,
  datasetName: null,
  datasetFromHub: false,
  nEpochs: 1,
  batchSize: 2,
  seed: 3407,
  suffix: null,
  extras: {
    "learning_rate": "2e-4",
    "load_in_4bit": true,
    "max_seq_length": 2048,
    "lora_r": 16,
    "lora_alpha": 16,
  },
};

const j = (value: unknown) => JSON.stringify(value);

function py(value: unknown): string {
  if (value === null || value === undefined) return "None";
  if (typeof value === "boolean") return value ? "True" : "False";
  if (Array.isArray(value)) return `[${value.map(py).join(", ")}]`;
  if (typeof value === "object") {
    const entries = Object.entries(value as Record<string, unknown>);
    return `{${entries.map(([key, item]) => `${j(key)}: ${py(item)}`).join(", ")}}`;
  }
  return j(value);
}

const IDENTIFIER = /^[A-Za-z_$][\w$]*$/;
const jsKey = (key: string) => (IDENTIFIER.test(key) ? key : j(key));

/** The create-job fields in wire order, the training file excluded. */
function jobFields(request: TrainingApiRequest) {
  return {
    model: request.model ?? TRAINING_API_PLACEHOLDER_MODEL,
    hyperparameters: { "n_epochs": request.nEpochs, "batch_size": request.batchSize },
    seed: request.seed,
    suffix: request.suffix,
  };
}

function datasetFile(request: TrainingApiRequest): string {
  return request.datasetName || TRAINING_API_DEFAULT_DATASET;
}

function pythonSnippet(request: TrainingApiRequest, base: string, apiKey: string) {
  const { model, hyperparameters, seed, suffix } = jobFields(request);
  const args = [
    `    model=${j(model)},`,
    "    training_file=training_file.id,",
    `    hyperparameters=${py(hyperparameters)},`,
    `    seed=${seed},`,
  ];
  if (suffix) args.push(`    suffix=${j(suffix)},`);
  const extras = Object.entries(request.extras);
  if (extras.length > 0) {
    args.push(
      "    extra_body={",
      ...extras.map(([key, value]) => `        ${j(key)}: ${py(value)},`),
      "    },",
    );
  }
  return `import time

from openai import OpenAI

client = OpenAI(base_url=${j(`${base}/v1`)}, api_key=${j(apiKey)})

with open(${j(datasetFile(request))}, "rb") as dataset:
    training_file = client.files.create(file=dataset, purpose="fine-tune")

job = client.fine_tuning.jobs.create(
${args.join("\n")}
)
print(job.id, job.status)

seen = set()
while True:
    job = client.fine_tuning.jobs.retrieve(job.id)
    events = client.fine_tuning.jobs.list_events(job.id, limit=100).data
    for event in reversed(events):
        if event.id not in seen:
            seen.add(event.id)
            print(event.message)
    if job.status in ("succeeded", "failed", "cancelled"):
        break
    time.sleep(10)
if job.status != "succeeded":
    raise RuntimeError(job.error)

reply = client.chat.completions.create(
    model=job.fine_tuned_model,
    messages=[{"role": "user", "content": "Hello!"}],
)
print(reply.choices[0].message.content)`;
}

function javascriptSnippet(
  request: TrainingApiRequest,
  base: string,
  apiKey: string,
) {
  const { model, hyperparameters, seed, suffix } = jobFields(request);
  const fields = [
    `  model: ${j(model)},`,
    "  training_file: trainingFile.id,",
    `  hyperparameters: { n_epochs: ${hyperparameters.n_epochs}, batch_size: ${hyperparameters.batch_size} },`,
    `  seed: ${seed},`,
  ];
  if (suffix) fields.push(`  suffix: ${j(suffix)},`);
  for (const [key, value] of Object.entries(request.extras)) {
    fields.push(`  ${jsKey(key)}: ${j(value)},`);
  }
  return `import fs from "node:fs";
import OpenAI from "openai";

const client = new OpenAI({ baseURL: ${j(`${base}/v1`)}, apiKey: ${j(apiKey)} });

const trainingFile = await client.files.create({
  file: fs.createReadStream(${j(datasetFile(request))}),
  purpose: "fine-tune",
});

let job = await client.fineTuning.jobs.create({
${fields.join("\n")}
});
console.log(job.id, job.status);

const seen = new Set();
while (true) {
  job = await client.fineTuning.jobs.retrieve(job.id);
  const events = await client.fineTuning.jobs.listEvents(job.id, { limit: 100 });
  for (const event of [...events.data].reverse()) {
    if (seen.has(event.id)) continue;
    seen.add(event.id);
    console.log(event.message);
  }
  if (["succeeded", "failed", "cancelled"].includes(job.status)) break;
  await new Promise((resolve) => setTimeout(resolve, 10000));
}
if (job.status !== "succeeded") throw new Error(JSON.stringify(job.error));

const reply = await client.chat.completions.create({
  model: job.fine_tuned_model,
  messages: [{ role: "user", content: "Hello!" }],
});
console.log(reply.choices[0].message.content);`;
}

/** The create-job body without `training_file`, as every language sends it: extras flat, no `extra_body` key. */
export function trainingApiJobBody(
  request: TrainingApiRequest,
): Record<string, unknown> {
  const { model, hyperparameters, seed, suffix } = jobFields(request);
  const body: Record<string, unknown> = { model, hyperparameters, seed };
  if (suffix) body.suffix = suffix;
  return { ...body, ...request.extras };
}

function bodyLines(request: TrainingApiRequest): string[] {
  return Object.entries(trainingApiJobBody(request)).map(
    ([key, value]) => `  ${j(key)}: ${j(value)}`,
  );
}

function bashSnippet(request: TrainingApiRequest, base: string, apiKey: string) {
  const lines = bodyLines(request).map(shSingle);
  return `BASE='${shSingle(base)}'
KEY='${shSingle(apiKey)}'
FILE_ID=$(curl -sSf "$BASE/v1/files" \\
  -H "Authorization: Bearer $KEY" \\
  -F purpose=fine-tune \\
  -F 'file=@${shSingle(datasetFile(request))}' | jq -r .id)
JOB=$(curl -sSf "$BASE/v1/fine_tuning/jobs" \\
  -H "Authorization: Bearer $KEY" \\
  -H "Content-Type: application/json" \\
  -d '{
  "training_file": "'"$FILE_ID"'",
${lines.join(",\n")}
}')
JOB_ID=$(jq -r .id <<<"$JOB")
STATUS=$(jq -r .status <<<"$JOB")
echo "$JOB_ID $STATUS"
SEEN=" "
while :; do
  JOB=$(curl -sSf "$BASE/v1/fine_tuning/jobs/$JOB_ID" -H "Authorization: Bearer $KEY")
  STATUS=$(jq -r .status <<<"$JOB")
  while read -r EVENT_ID MESSAGE; do
    case "$SEEN" in
      *" $EVENT_ID "*) ;;
      *) SEEN="$SEEN$EVENT_ID "; echo "$MESSAGE" ;;
    esac
  done < <(curl -sSf "$BASE/v1/fine_tuning/jobs/$JOB_ID/events?limit=100" \\
    -H "Authorization: Bearer $KEY" \\
    | jq -r '.data | reverse[] | "\\(.id) \\(.message | gsub("\\n"; " "))"')
  case "$STATUS" in succeeded|failed|cancelled|"") break ;; esac
  sleep 10
done
if [ "$STATUS" = succeeded ]; then
  MODEL=$(jq -r .fine_tuned_model <<<"$JOB")
  curl -sSf "$BASE/v1/chat/completions" \\
    -H "Authorization: Bearer $KEY" \\
    -H "Content-Type: application/json" \\
    -d "$(jq -n --arg model "$MODEL" '{model: $model, messages: [{role: "user", content: "Hello!"}]}')" \\
    | jq -r '.choices[0].message.content'
else
  jq .error <<<"$JOB"
fi`;
}

function powershellSnippet(
  request: TrainingApiRequest,
  base: string,
  apiKey: string,
) {
  return `$base = '${psSingle(base)}'
$key = '${psSingle(apiKey)}'
$file = curl.exe -sSf "$base/v1/files" \`
  -H "Authorization: Bearer $key" \`
  -F purpose=fine-tune \`
  -F 'file=@${psSingle(datasetFile(request))}' | ConvertFrom-Json
$settings = @'
${bodyLines(request).join(",\n")}
'@
$body = "{\`n  \`"training_file\`": \`"$($file.id)\`",\`n$settings\`n}"
[IO.File]::WriteAllText("$PWD\\body.json", $body)
$job = curl.exe -sSf "$base/v1/fine_tuning/jobs" \`
  -H "Authorization: Bearer $key" \`
  -H "Content-Type: application/json" \`
  -d "@body.json" | ConvertFrom-Json
"$($job.id) $($job.status)"
$seen = @{}
while ($true) {
  $job = curl.exe -sSf "$base/v1/fine_tuning/jobs/$($job.id)" -H "Authorization: Bearer $key" | ConvertFrom-Json
  if (-not $job) { break }
  $events = @((curl.exe -sSf "$base/v1/fine_tuning/jobs/$($job.id)/events?limit=100" -H "Authorization: Bearer $key" | ConvertFrom-Json).data)
  [array]::Reverse($events)
  foreach ($item in $events) {
    if (-not $seen.ContainsKey($item.id)) {
      $seen[$item.id] = $true
      $item.message
    }
  }
  if ($job.status -in "succeeded", "failed", "cancelled") { break }
  Start-Sleep -Seconds 10
}
if ($job.status -eq "succeeded") {
  $chat = @{ model = $job.fine_tuned_model; messages = @(@{ role = "user"; content = "Hello!" }) } | ConvertTo-Json -Depth 5
  [IO.File]::WriteAllText("$PWD\\chat.json", $chat)
  $reply = curl.exe -sSf "$base/v1/chat/completions" \`
    -H "Authorization: Bearer $key" \`
    -H "Content-Type: application/json" \`
    -d "@chat.json" | ConvertFrom-Json
  $reply.choices[0].message.content
} else {
  $job.error
}`;
}

/** Upload, create, follow the job's events until it ends, then chat with the trained model. */
export function buildTrainingApiSnippet(
  request: TrainingApiRequest,
  { base, apiKey, lang, os }: TrainingApiSnippetInput,
): string {
  if (lang === "python") return pythonSnippet(request, base, apiKey);
  if (lang === "javascript") return javascriptSnippet(request, base, apiKey);
  return os === "windows"
    ? powershellSnippet(request, base, apiKey)
    : bashSnippet(request, base, apiKey);
}

export function buildTrainingCancelSnippet({
  base,
  apiKey,
  lang,
  os,
}: TrainingApiSnippetInput): string {
  const jobId = "ftjob-YOUR_JOB_ID";
  if (lang === "python") {
    return `from openai import OpenAI

client = OpenAI(base_url=${j(`${base}/v1`)}, api_key=${j(apiKey)})
print(client.fine_tuning.jobs.cancel(${j(jobId)}).status)`;
  }
  if (lang === "javascript") {
    return `import OpenAI from "openai";

const client = new OpenAI({ baseURL: ${j(`${base}/v1`)}, apiKey: ${j(apiKey)} });
console.log((await client.fineTuning.jobs.cancel(${j(jobId)})).status);`;
  }
  if (os === "windows") {
    return `$base = '${psSingle(base)}'
$key = '${psSingle(apiKey)}'
(curl.exe -sSf -X POST "$base/v1/fine_tuning/jobs/${jobId}/cancel" -H "Authorization: Bearer $key" | ConvertFrom-Json).status`;
  }
  return `BASE='${shSingle(base)}'
KEY='${shSingle(apiKey)}'
curl -sSf -X POST "$BASE/v1/fine_tuning/jobs/${jobId}/cancel" -H "Authorization: Bearer $KEY" | jq -r .status`;
}

const TRAIN = {
  model: "unsloth/Llama-3.2-1B-Instruct",
  dataset: "mlabonne/FineTome-100k",
  maxSteps: 60,
  imageBase: "stabilityai/stable-diffusion-xl-base-1.0",
  imageData: "my-images",
  imageOut: "my-images-lora",
  imagePrompt: "a photo of sks cat",
  imageSteps: 500,
} as const;

const trainBody = {
  model_name: TRAIN.model,
  training_type: "LoRA/QLoRA",
  hf_dataset: TRAIN.dataset,
  format_type: "auto",
  max_steps: TRAIN.maxSteps,
};
// The preflight refuses uncaptioned images; instance_prompt captions those without a .txt.
const imageTrainBody = {
  base_model: TRAIN.imageBase,
  data_dir: TRAIN.imageData,
  output_dir: TRAIN.imageOut,
  instance_prompt: TRAIN.imagePrompt,
  train_steps: TRAIN.imageSteps,
};

// Uploads to an existing dataset add to it, so every run names a new one and splices the name into the body.
const imageDataDir = (body: string, expression: string): string =>
  body.replace(JSON.stringify(TRAIN.imageData), () => expression);

// The scripts stop at the first refused request or failed run, and follow only the jobs they started. Bash runs in
// a subshell and PowerShell in a script block, so stopping leaves a pasted-into terminal open.
function curlTrainingUnix(base: string, key: string): string {
  return `(
BASE='${shSingle(base)}'
KEY='${shSingle(key)}'
JOB=$(curl -sSf "$BASE/api/train/start" \\
  -H "Authorization: Bearer $KEY" \\
  -H "Content-Type: application/json" \\
  -d '${shSingle(JSON.stringify(trainBody, null, 2))}') || exit 1
jq -r .message <<<"$JOB"
[ "$(jq -r .status <<<"$JOB")" = error ] && exit 1
JOB_ID=$(jq -r .job_id <<<"$JOB")
echo "$JOB_ID"
while :; do
  STATUS=$(curl -sSf "$BASE/api/train/status" -H "Authorization: Bearer $KEY") || exit 1
  if [ "$(jq -r .job_id <<<"$STATUS")" != "$JOB_ID" ]; then
    echo "Another run replaced $JOB_ID" >&2
    exit 1
  fi
  jq -r '"\\(.phase) \\(.error // .message)"' <<<"$STATUS"
  case "$(jq -r .phase <<<"$STATUS")" in completed|stopped) break ;; error) exit 1 ;; esac
  sleep 10
done

DATASET=${TRAIN.imageData}-$(date +%s)
curl -sSf "$BASE/api/train/diffusion/dataset" \\
  -H "Authorization: Bearer $KEY" \\
  -F name="$DATASET" -F files=@cat1.png -F files=@cat2.png || exit 1
JOB=$(curl -sSf "$BASE/api/train/diffusion/start" \\
  -H "Authorization: Bearer $KEY" \\
  -H "Content-Type: application/json" \\
  -d '${imageDataDir(shSingle(JSON.stringify(imageTrainBody, null, 2)), `"'"$DATASET"'"`)}') || exit 1
JOB_ID=$(jq -r .job_id <<<"$JOB")
while :; do
  STATUS=$(curl -sSf "$BASE/api/train/diffusion/status" -H "Authorization: Bearer $KEY") || exit 1
  if [ "$(jq -r .job_id <<<"$STATUS")" != "$JOB_ID" ]; then
    echo "Another run replaced $JOB_ID" >&2
    exit 1
  fi
  jq -r '"\\(.status) \\(.step)/\\(.total_steps) \\(.message)"' <<<"$STATUS"
  case "$(jq -r .status <<<"$STATUS")" in completed|stopped) break ;; error) exit 1 ;; esac
  sleep 10
done
)

# Stop the LLM run early and save a checkpoint, from another terminal:
# curl ${base}/api/train/stop -H "Authorization: Bearer ${key}" \\
#   -H "Content-Type: application/json" -d '{"expected_job_id": "YOUR_JOB_ID", "save": true}'`;
}

function curlTrainingWindows(base: string, key: string): string {
  return `& {
  $base = '${psSingle(base)}'
  $key = '${psSingle(key)}'
  $body = '${psSingle(JSON.stringify(trainBody, null, 2))}'
  Set-Content -Path train.json -Value $body -Encoding ascii
  $job = curl.exe -sSf "$base/api/train/start" \`
    -H "Authorization: Bearer $key" \`
    -H "Content-Type: application/json" \`
    -d "@train.json" | ConvertFrom-Json
  if (-not $job) { throw "Training did not start" }
  if ($job.status -eq "error") { throw $job.message }
  "$($job.job_id) $($job.message)"
  while ($true) {
    $status = curl.exe -sSf "$base/api/train/status" -H "Authorization: Bearer $key" | ConvertFrom-Json
    if (-not $status) { throw "Could not read the training status" }
    if ($status.job_id -ne $job.job_id) { throw "Another run replaced $($job.job_id)" }
    "$($status.phase) $($status.message)"
    if ($status.phase -eq "error") { throw $status.error }
    if ($status.phase -in "completed", "stopped") { break }
    Start-Sleep -Seconds 10
  }

  $dataset = "${TRAIN.imageData}-$(Get-Date -Format yyyyMMddHHmmss)"
  $upload = curl.exe -sSf "$base/api/train/diffusion/dataset" \`
    -H "Authorization: Bearer $key" \`
    -F "name=$dataset" -F "files=@cat1.png" -F "files=@cat2.png" | ConvertFrom-Json
  if (-not $upload) { throw "The images were not uploaded" }
  $body = '${imageDataDir(psSingle(JSON.stringify(imageTrainBody, null, 2)), `"' + $dataset + '"`)}'
  Set-Content -Path image-train.json -Value $body -Encoding ascii
  $job = curl.exe -sSf "$base/api/train/diffusion/start" \`
    -H "Authorization: Bearer $key" \`
    -H "Content-Type: application/json" \`
    -d "@image-train.json" | ConvertFrom-Json
  if (-not $job) { throw "Image training did not start" }
  while ($true) {
    $status = curl.exe -sSf "$base/api/train/diffusion/status" -H "Authorization: Bearer $key" | ConvertFrom-Json
    if (-not $status) { throw "Could not read the image training status" }
    if ($status.job_id -ne $job.job_id) { throw "Another run replaced $($job.job_id)" }
    "$($status.status) $($status.step)/$($status.total_steps) $($status.message)"
    if ($status.status -eq "error") { throw $status.message }
    if ($status.status -in "completed", "stopped") { break }
    Start-Sleep -Seconds 10
  }
}

# Stop the LLM run early and save a checkpoint, from another window:
# Set-Content stop.json '{"expected_job_id": "YOUR_JOB_ID", "save": true}' -Encoding ascii
# curl.exe ${base}/api/train/stop -H "Authorization: Bearer ${key}" -H "Content-Type: application/json" -d "@stop.json"`;
}

// Strings and numbers only, so the JSON text is also a Python dict literal.
const pyDict = (body: object): string => JSON.stringify(body, null, 4);

function pythonTrainingSnippet(base: string, key: string): string {
  return `import time
import requests

BASE = ${j(base)}
HEADERS = {"Authorization": ${j(`Bearer ${key}`)}}

# LLM LoRA fine-tune
r = requests.post(f"{BASE}/api/train/start", headers=HEADERS, json=${pyDict(trainBody)})
r.raise_for_status()
started = r.json()
# "error" means another job is running; its job_id is not this run's.
if started["status"] == "error":
    raise SystemExit(started["message"])
job_id = started["job_id"]

while True:
    r = requests.get(f"{BASE}/api/train/status", headers=HEADERS)
    r.raise_for_status()
    status = r.json()
    if status["job_id"] != job_id:
        raise SystemExit(f"Another run replaced {job_id}")
    print(status["phase"], status["message"])
    if status["phase"] in ("completed", "error", "stopped"):
        break
    time.sleep(10)
if status["phase"] == "error":
    raise SystemExit(status["error"] or status["message"])

# Stop early and save a checkpoint:
# requests.post(f"{BASE}/api/train/stop", headers=HEADERS,
#               json={"expected_job_id": job_id, "save": True})

# Image (SDXL) LoRA: upload images (+ optional .txt captions), then train
dataset = f"${TRAIN.imageData}-{int(time.time())}"
files = [("files", open(p, "rb")) for p in ["cat1.png", "cat2.png"]]
requests.post(f"{BASE}/api/train/diffusion/dataset", headers=HEADERS,
              data={"name": dataset}, files=files).raise_for_status()
r = requests.post(f"{BASE}/api/train/diffusion/start", headers=HEADERS, json=${imageDataDir(pyDict(imageTrainBody), "dataset")})
r.raise_for_status()
job_id = r.json()["job_id"]

while True:
    r = requests.get(f"{BASE}/api/train/diffusion/status", headers=HEADERS)
    r.raise_for_status()
    status = r.json()
    if status["job_id"] != job_id:
        raise SystemExit(f"Another run replaced {job_id}")
    print(status["status"], f'{status["step"]}/{status["total_steps"]}', status["message"])
    if status["status"] in ("completed", "error", "stopped"):
        break
    time.sleep(10)
if status["status"] == "error":
    raise SystemExit(status["message"])`;
}

/** Languages the `/api/train` example is written in. */
export type NativeTrainingLang = Exclude<AudioApiLang, "javascript">;

/** One LLM LoRA run on `/api/train`, then one SDXL LoRA run on `/api/train/diffusion`. */
export function buildNativeTrainingSnippet({
  base,
  apiKey,
  lang,
  os,
}: TrainingApiSnippetInput & { lang: NativeTrainingLang }): string {
  if (lang === "python") return pythonTrainingSnippet(base, apiKey);
  return os === "windows"
    ? curlTrainingWindows(base, apiKey)
    : curlTrainingUnix(base, apiKey);
}
