// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type CachedModelRepo,
  getInferenceStatus,
  listCachedModels,
  listGgufVariants,
  loadModel,
  streamChatCompletions,
  unloadModel,
} from "@/features/chat/api/chat-api";
import {
  isExternalModelId,
  parseExternalModelId,
} from "@/features/chat/external-providers";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import {
  buildShortRequest,
  resolveExternalRouting,
} from "@/features/chat/utils/chat-title";
import { prepareHfTokenForUse } from "@/features/hf-auth";
import { DOWNLOAD_KIND } from "@/features/hub/download-manager/constants";
import {
  downloadManager,
  jobKeyOf,
  selectActiveJob,
  subscribeJobListeners,
  useDownloadManagerStore,
} from "@/features/hub/download-manager/download-manager-controller";
import {
  modelIdsMatch,
  pinnedCheckpoint,
  servedCheckpoint,
} from "@/features/hub/lib/model-identity";
import { useHfTokenStore } from "@/features/hub/stores/hf-token-store";
import { createNavigationNonce } from "@/lib/navigation-nonce";
import { isTranslationHeldSlot } from "@/lib/translation-models";
import { detectTranslateLanguage } from "./detect-language";
import {
  CHAT_TRANSLATE_MODEL,
  CUSTOM_TRANSLATE_MODEL,
  type CustomTranslateModel,
  TRANSLATE_CONTEXT_TOKENS,
  TRANSLATE_MAX_TOKENS,
  type TranslateModelId,
  type TranslateSampling,
  dedicatedTranslateModel,
  translateMessages,
  translateModelSampling,
  translatePromptModel,
} from "./models";
import { quantOnDisk } from "./quant-on-disk";
import {
  type NameSpelling,
  annotateNames,
  findNames,
  nameInsideName,
  nameSpelling,
  namesAreCapitalised,
  spellingWithin,
  stripTags,
} from "./translate-names";
import {
  type OverlapOptions,
  type PartRequest,
  runParts,
  translateOverlap,
} from "./translate-overlap";
import {
  parseSubtitles,
  translateSubtitles,
  translateTextList,
} from "./translate-subtitles";
import {
  type TranslateChunk,
  type TranslatePromptOptions,
  joinPassage,
  restoreChunkWhitespace,
  splitForTranslation,
  stripLeadingReasoning,
} from "./translate-text";

export type TranslateRunErrorCode =
  | "noChatModel"
  | "downloadFailed"
  | "unavailable"
  | "cutOff"
  | "filtered";

export class TranslateRunError extends Error {
  readonly code: TranslateRunErrorCode;
  constructor(code: TranslateRunErrorCode) {
    super(code);
    this.code = code;
  }
}

export type TranslatePhase =
  | { kind: "preparing" }
  | { kind: "downloading"; downloadedBytes: number; totalBytes: number }
  | { kind: "loading" }
  | { kind: "translating"; part: number; parts: number };

export type TranslateRunOptions = {
  text: string;
  prompt: TranslatePromptOptions;
  modelId: TranslateModelId;
  custom: CustomTranslateModel | null;
  sampling?: { temperature?: number; top_p?: number };
  signal: AbortSignal;
  onPhase: (phase: TranslatePhase) => void;
  onOutput: (output: string) => void;
};

function deltaText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((part) =>
      typeof part === "string"
        ? part
        : part &&
            typeof part === "object" &&
            (part as { type?: unknown }).type === "text"
          ? String((part as { text?: unknown }).text ?? "")
          : "",
    )
    .join("");
}

function isServing(
  status: Awaited<ReturnType<typeof getInferenceStatus>>,
  repo: string,
): boolean {
  if (status.loading.some((id) => modelIdsMatch(id, repo))) return false;
  return [
    status.active_model,
    ...(status.serving ?? []),
    ...(status.serving_checkpoints ?? []),
  ].some((id) => modelIdsMatch(id, repo));
}

type LocalModel = {
  repo: string;
  /** Null for a model with no quants to pick from; the load fetches whatever it needs. */
  variant: string | null;
  sizeBytes: number;
  fp8?: true;
};

type CachedModelsListing = () => Promise<readonly CachedModelRepo[]>;

/** One /api/hub/cached-models read shared by every row of a probe pass, fetched on first use. */
export function sharedCachedModelsListing(
  signal?: AbortSignal,
): CachedModelsListing {
  let listing: Promise<readonly CachedModelRepo[]> | null = null;
  return () => (listing ??= listCachedModels(undefined, signal));
}

async function repoOnDisk(
  repo: string,
  list: CachedModelsListing,
): Promise<boolean | null> {
  try {
    const wanted = repo.toLowerCase();
    const row = (await list()).find(
      (entry) => entry.repo_id.toLowerCase() === wanted,
    );
    return row !== undefined && row.partial !== true;
  } catch {
    return null;
  }
}

/** Disk first: a quant already on disk needs no Hub listing. `remote: false` never asks the Hub. */
export async function translateModelDownloaded(
  model: LocalModel,
  signal?: AbortSignal,
  options?: { remote?: boolean; cachedModels?: CachedModelsListing },
): Promise<boolean | null> {
  const quant = model.variant?.toLowerCase();
  if (!quant)
    return model.fp8
      ? repoOnDisk(
          model.repo,
          options?.cachedModels ?? (() => listCachedModels(undefined, signal)),
        )
      : null;
  return quantOnDisk(
    quant,
    async (localOnly) =>
      (await listGgufVariants(model.repo, undefined, { signal, localOnly }))
        .variants,
    { remote: options?.remote !== false, signal },
  );
}

async function downloadModel(
  model: LocalModel,
  hfToken: string | null,
  signal: AbortSignal,
  onPhase: (phase: TranslatePhase) => void,
): Promise<void> {
  const prepared = await prepareHfTokenForUse(hfToken);
  signal.throwIfAborted();
  if (!prepared.proceed) throw new DOMException("Aborted", "AbortError");

  const kind = DOWNLOAD_KIND.MODEL;
  const jobKey = jobKeyOf(kind, model.repo, model.variant);
  const ours = (variant: string | null) =>
    (variant ?? "").toLowerCase() === (model.variant ?? "").toLowerCase();
  onPhase({
    kind: "downloading",
    downloadedBytes: 0,
    totalBytes: model.sizeBytes,
  });

  // A job still cancelling from an earlier Stop would be joined, and its cancellation end this run.
  await new Promise<void>((resolve, reject) => {
    const cancelling = () =>
      useDownloadManagerStore.getState().jobs[jobKey]?.state === "cancelling";
    if (!cancelling()) {
      resolve();
      return;
    }
    const unsubscribe = useDownloadManagerStore.subscribe(() => {
      if (cancelling()) return;
      unsubscribe();
      signal.removeEventListener("abort", onAbort);
      resolve();
    });
    const onAbort = () => {
      unsubscribe();
      reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });

  await new Promise<void>((resolve, reject) => {
    const cleanups: Array<() => void> = [];
    let settled = false;
    const finish = (error?: unknown) => {
      if (settled) return;
      settled = true;
      for (const cleanup of cleanups) cleanup();
      if (error === undefined) resolve();
      else reject(error);
    };
    const cancelJob = () => {
      const active = selectActiveJob(
        useDownloadManagerStore.getState(),
        kind,
        model.repo,
        model.variant,
      );
      if (active && active.state !== "cancelling")
        void downloadManager.cancel(active.key);
    };
    // Before the start request, so a fast completion cannot be missed.
    cleanups.push(
      subscribeJobListeners(kind, model.repo, {
        onComplete: (variant) => ours(variant) && finish(),
        onCancelled: (variant) =>
          ours(variant) && finish(new DOMException("Aborted", "AbortError")),
        onError: (variant) =>
          ours(variant) && finish(new TranslateRunError("downloadFailed")),
      }),
      useDownloadManagerStore.subscribe((state) => {
        const job = state.jobs[jobKey];
        if (!job) return;
        if (signal.aborted) {
          cancelJob();
          return;
        }
        onPhase({
          kind: "downloading",
          downloadedBytes: job.downloadedBytes,
          totalBytes: job.expectedBytes || model.sizeBytes,
        });
      }),
    );
    // Stop means stop: the user asked for a translation, not for a model in the background.
    const onAbort = () => {
      cancelJob();
      finish(signal.reason ?? new DOMException("Aborted", "AbortError"));
    };
    signal.addEventListener("abort", onAbort, { once: true });
    cleanups.push(() => signal.removeEventListener("abort", onAbort));

    void downloadManager
      .requestStart({
        kind,
        repoId: model.repo,
        variant: model.variant,
        expectedBytes: model.sizeBytes,
      })
      .then(
        (outcome) => {
          if (outcome === "started" && signal.aborted) cancelJob();
          // "conflict" and "busy" are settled in the Hub's download card; "error" already toasted.
          if (outcome !== "started")
            finish(new TranslateRunError("downloadFailed"));
        },
        () => finish(new TranslateRunError("downloadFailed")),
      );
  });
}

async function ensureLocalModel(
  model: LocalModel,
  signal: AbortSignal,
  onPhase: (phase: TranslatePhase) => void,
): Promise<string> {
  // A bare repo id matches any loaded quant of it, so the picked quant is part of the id.
  const requestModel = model.variant
    ? `${model.repo}:${model.variant}`
    : model.repo;
  const status = await getInferenceStatus(signal, requestModel);
  if (
    isServing(status, model.repo) &&
    (!model.variant ||
      (modelIdsMatch(status.active_model, model.repo) &&
        status.gguf_variant?.toLowerCase() === model.variant.toLowerCase()))
  )
    return requestModel;

  const hfToken = useHfTokenStore.getState().token || null;
  // An unreadable listing is left to the load, which fetches a missing file itself.
  if (
    (model.variant || model.fp8) &&
    (await translateModelDownloaded(model, signal)) === false
  ) {
    signal.throwIfAborted();
    await downloadModel(model, hfToken, signal, onPhase);
  }
  signal.throwIfAborted();
  onPhase({ kind: "loading" });
  // A dropped fetch does not stop the server's load; this cancel id does, and never unloads a resident model.
  const loadRequestId = createNavigationNonce();
  let sent = false;
  const cancelLoad = () => {
    if (!sent) return;
    void unloadModel({
      model_path: model.repo,
      cancel_load_request_id: loadRequestId,
    }).catch(() => {});
  };
  signal.addEventListener("abort", cancelLoad, { once: true });
  try {
    await loadModel(
      {
        model_path: model.repo,
        gguf_variant: model.variant,
        hf_token: hfToken,
        max_seq_length: TRANSLATE_CONTEXT_TOKENS,
        load_in_4bit: true,
        is_lora: false,
        // Beside the chat model under Keep multiple models loaded; the server ignores this when off.
        alongside: true,
        load_request_id: loadRequestId,
      },
      {
        signal,
        runtime: "translate",
        onRequestStart: () => {
          sent = true;
        },
      },
    );
  } finally {
    signal.removeEventListener("abort", cancelLoad);
  }
  return requestModel;
}

async function chatModel(signal: AbortSignal): Promise<string> {
  const { params, loadedModels, activeGgufVariant } =
    useChatRuntimeStore.getState();
  const picked = params.checkpoint;
  if (isExternalModelId(picked)) return picked;
  // Two loaded quants of a repo both answer to its bare id: only the quant's own name reaches it.
  const served = servedCheckpoint(loadedModels, picked, activeGgufVariant);
  // The slot serving Chat's pick, which is not the primary under Keep multiple models loaded.
  const status = await getInferenceStatus(signal, served || undefined);
  if (
    !status.active_model ||
    status.is_audio ||
    status.is_diffusion ||
    isTranslationHeldSlot(status.active_model, picked)
  ) {
    throw new TranslateRunError("noChatModel");
  }
  // Pinned: a quant loaded beside it mid-translation would take the bare repo id.
  const pinned = pinnedCheckpoint(served, activeGgufVariant);
  return pinned !== picked ? pinned : status.active_model;
}

/** A provider's model by its own id, never the internal `external::...` one. */
export function translateModelName(requestModel: string): string {
  return parseExternalModelId(requestModel)?.modelId ?? requestModel;
}

type Request = Parameters<typeof streamChatCompletions>[0];

async function baseRequest(
  sampling: TranslateSampling | null,
  requestModel: string,
): Promise<Request> {
  if (sampling) {
    return {
      model: requestModel,
      messages: [],
      stream: true,
      max_tokens: TRANSLATE_MAX_TOKENS,
      ...sampling,
      enable_tools: false,
      enable_thinking: false,
    };
  }
  const base = await buildShortRequest(requestModel, "", "");
  if (!base) throw new TranslateRunError("unavailable");
  // A provider's own minimum can sit above this cap.
  return {
    ...base,
    max_tokens: Math.max(base.max_tokens ?? 0, TRANSLATE_MAX_TOKENS),
  };
}

type TranslateSetup = Omit<TranslateRunOptions, "text" | "onOutput">;

type Complete = (
  source: string,
  request?: Partial<PartRequest> & { names?: readonly NameSpelling[] },
) => Promise<string>;

/** Local models take one part at a time: their slots share one context window. */
function connectionOverlap(requestModel: string): OverlapOptions | undefined {
  const routing = resolveExternalRouting(requestModel);
  if (routing.kind !== "external") return undefined;
  return { key: requestModel, limit: translateOverlap(routing.provider) };
}

async function prepareTranslation(options: TranslateSetup): Promise<{
  complete: Complete;
  model: string;
  requestModel: string;
}> {
  const { prompt, modelId, signal, onPhase } = options;
  onPhase({ kind: "preparing" });
  const dedicated = dedicatedTranslateModel(modelId);
  const custom = modelId === CUSTOM_TRANSLATE_MODEL ? options.custom : null;
  if (modelId === CUSTOM_TRANSLATE_MODEL && !custom)
    throw new TranslateRunError("unavailable");
  const local: LocalModel | null =
    dedicated ??
    (custom && !isExternalModelId(custom.id)
      ? {
          repo: custom.id,
          variant: custom.variant,
          sizeBytes: custom.sizeBytes ?? 0,
        }
      : null);
  const requestModel = local
    ? await ensureLocalModel(local, signal, onPhase)
    : (custom?.id ?? (await chatModel(signal)));
  const promptModel = translatePromptModel(modelId, custom);
  const base = await baseRequest(
    translateModelSampling(modelId, custom),
    requestModel,
  );
  // Only fields already sent: some providers reject temperature.
  for (const [key, value] of Object.entries(options.sampling ?? {})) {
    if (key in base) Object.assign(base, { [key]: value });
  }

  const complete: Complete = async (source, request) => {
    let raw = "";
    let finishReason: string | null = null;
    const stream = streamChatCompletions(
      {
        ...base,
        messages: translateMessages(promptModel, source, {
          ...prompt,
          names: request?.names,
        }),
      },
      request?.signal ?? signal,
      undefined,
      false,
      { useChatModel: modelId === CHAT_TRANSLATE_MODEL },
    );
    for await (const event of stream) {
      const choice = event.choices?.[0];
      // A later usage chunk has no finish reason; it must not erase this one.
      finishReason = choice?.finish_reason ?? finishReason;
      const delta = deltaText(choice?.delta?.content || choice?.delta?.refusal);
      if (!delta) continue;
      raw += delta;
      request?.onText?.(stripLeadingReasoning(raw).trimStart());
    }
    // Either stop leaves a partial passage: never one to save as a finished translation.
    if (finishReason === "length") throw new TranslateRunError("cutOff");
    if (finishReason === "content_filter")
      throw new TranslateRunError("filtered");
    return stripLeadingReasoning(raw);
  };
  return {
    complete,
    model: dedicated?.label ?? custom?.name ?? translateModelName(requestModel),
    requestModel,
  };
}

const probeCache = new WeakMap<
  Map<string, string | null>,
  Map<string, string | null>
>();

async function spellNames(
  text: string,
  complete: Complete,
  known: Map<string, string | null>,
  signal: AbortSignal,
): Promise<{ names: NameSpelling[]; unused: Map<string, string> }> {
  const found = findNames(text);
  // Full names first, so a surname in the same passage is checked against them.
  const ordered = [
    ...found.filter((name) => !found.some((o) => nameInsideName(name, o))),
    ...found.filter((name) => found.some((o) => nameInsideName(name, o))),
  ];
  const names: NameSpelling[] = [];
  // Spellings of names left out of the guide: they still claim their mentions.
  const unused = new Map<string, string>();
  // Unaccepted answers live here, so a rejected one never becomes a longer name.
  let probes = probeCache.get(known);
  if (!probes) {
    probes = new Map();
    probeCache.set(known, probes);
  }
  const ask = async (source: string): Promise<string | null> => {
    if (known.has(source)) return known.get(source) ?? null;
    if (!probes.has(source)) {
      let target: string | null = null;
      try {
        target = nameSpelling(source, await complete(source));
      } catch (error) {
        signal.throwIfAborted();
        if (!(error instanceof TranslateRunError)) throw error;
      }
      probes.set(source, target);
    }
    return probes.get(source) ?? null;
  };
  for (const source of ordered) {
    // Any spelled longer name counts, from this passage or an earlier one.
    const longer = [...known].flatMap(([other, target]) =>
      target && nameInsideName(source, other) ? [target] : [],
    );
    const spelled = await ask(source);
    if (longer.length === 0) {
      known.set(source, spelled);
    } else if (!spelled) {
      continue;
    } else if (!longer.some((target) => spellingWithin(spelled, target))) {
      // A different answer may be a misreading (Way as a common word) or
      // another referent (Jordan beside Michael Jordan): the passage decides.
      unused.set(source, spelled);
      continue;
    } else {
      known.set(source, spelled);
    }
    if (spelled) names.push({ source, target: spelled });
  }
  return { names, unused };
}

export async function runTranslation(
  options: TranslateRunOptions,
): Promise<{ output: string; model: string }> {
  const { text, signal, onPhase, onOutput } = options;
  const { complete, model, requestModel } = await prepareTranslation(options);
  const subtitles = parseSubtitles(text);
  const keepNames =
    options.prompt.keepNames === true &&
    namesAreCapitalised(
      options.prompt.sourceCode ??
        detectTranslateLanguage(
          subtitles
            ? subtitles.cues.map((cue) => stripTags(cue.text)).join("\n")
            : text,
        ),
    );
  // Kept names carry over from one passage to the next.
  const overlap = keepNames ? undefined : connectionOverlap(requestModel);
  const spellings = new Map<string, string | null>();
  // Cues are annotated right after their batch, so its rejections apply.
  let leftOut = new Map<string, string>();
  const annotated = new Set<string>();
  let output = "";
  if (subtitles) {
    output = await translateSubtitles(
      subtitles,
      async (source, request) =>
        complete(source, {
          ...request,
          names: keepNames
            ? await spellNames(source, complete, spellings, signal).then(
                ({ names, unused }) => {
                  leftOut = unused;
                  return names;
                },
              )
            : [],
        }),
      {
        signal,
        overlap,
        onPhase,
        onOutput,
        annotate: keepNames
          ? (cue, source) =>
              annotateNames(
                cue,
                findNames(source).flatMap((name) => {
                  const target = spellings.get(name);
                  return target && !leftOut.has(name)
                    ? [{ source: name, target }]
                    : [];
                }),
                annotated,
                findNames(source).flatMap((name) => {
                  const target = leftOut.get(name);
                  return target ? [target] : [];
                }),
              )
          : undefined,
      },
    );
  } else {
    const chunks = splitForTranslation(text);
    const passages = chunks.filter((chunk) => chunk.text);
    const parts = passages.length;
    const takePassage = runParts({
      parts,
      signal,
      overlap,
      start: async (index, request) => {
        const source = passages[index].text;
        const { names, unused } = keepNames
          ? await spellNames(source, complete, spellings, signal)
          : { names: [], unused: new Map<string, string>() };
        return annotateNames(
          await request((sent) => complete(source, { ...sent, names })),
          names,
          annotated,
          [...unused.values()],
        );
      },
    });
    let part = 0;
    let previous: TranslateChunk | undefined;
    for (const chunk of chunks) {
      signal.throwIfAborted();
      if (!chunk.text) {
        output += chunk.after;
        onOutput(output);
        continue;
      }
      part += 1;
      onPhase({ kind: "translating", part, parts });
      const translated = await takePassage(part - 1, (partial) =>
        onOutput(joinPassage(output, partial, previous, chunk)),
      );
      output = joinPassage(
        output,
        restoreChunkWhitespace(chunk, translated),
        previous,
        chunk,
      );
      previous = chunk;
      onOutput(output);
    }
  }
  return { output, model };
}

/** Each text translated on its own, in numbered batches like subtitle cues. */
export async function runTextListTranslation(
  options: TranslateSetup & { texts: readonly string[] },
): Promise<string[]> {
  const { complete, requestModel } = await prepareTranslation(options);
  return translateTextList(options.texts, complete, {
    signal: options.signal,
    overlap: connectionOverlap(requestModel),
    onPhase: options.onPhase,
  });
}
