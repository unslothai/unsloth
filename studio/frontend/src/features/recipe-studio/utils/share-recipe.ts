// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Saving drops blank args, so this placeholder must stay non-empty.
const PLACEHOLDER = "YOUR_VALUE";

const HARMLESS_HEADERS = new Set([
  "accept",
  "accept-encoding",
  "accept-language",
  "anthropic-beta",
  "anthropic-version",
  "api-version",
  "content-type",
  "http-referer",
  "openai-beta",
  "referer",
  "user-agent",
  "x-openrouter-categories",
  "x-openrouter-title",
  "x-title",
]);

const SECRET_NAME =
  /((api|access|account|app|auth|functions|master|private|secret|service|signing|subscription)keys?|secret|passw(or)?d|passphrase|pwd|credentials?|authorization|bearer|cookie|signature|token)$|^(auth|key|pat|sig)$/;
const VOCABULARY_TOKEN =
  /^(bos|cls|end|eos|image|mask|pad|sep|start|stop|unk)token$/;
const KNOWN_TOKEN =
  /\b(sk-|hf_|gh[opsu]_|github_pat_|glpat-|gsk_|nvapi-|xox[abps]-|AIza)[\w-]{16,}/g;

// Only names a variable, so it holds no secret. `${NAME:-value}` could.
const REFERENCE = /^["']?((Bearer|Basic|token)\s+)?(\$\{\w+\}:?)+["']?$/i;

// `accounts/<id>` and the like say where a request goes, they are no credential.
const RESOURCE_PATH =
  /\/(accounts?|deployments?|endpoints?|models?|organizations?|orgs?|projects?|resourcegroups|subscriptions|workspaces?)$/i;

type Json = Record<string, unknown>;

function isObject(value: unknown): value is Json {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function isSecretName(name: string): boolean {
  const plain = name.toLowerCase().replace(/[^a-z0-9]/g, "");
  return SECRET_NAME.test(plain) && !VOCABULARY_TOKEN.test(plain);
}

function looksGenerated(segment: string): boolean {
  return (
    segment.length >= 20 &&
    (segment.match(/[a-z\d]{20,}/gi) ?? []).some(
      (run) => /\d/.test(run) && /[a-z]/i.test(run),
    )
  );
}

function redactPath(url: string): string {
  return url.replace(
    /\/([\w~%=-]+)(?=[/?#]|$)/g,
    (match, segment: string, offset: number) =>
      looksGenerated(segment) &&
      !RESOURCE_PATH.test(url.slice(0, offset))
        ? `/${PLACEHOLDER}`
        : match,
  );
}

function runBefore(text: string, end: number, char: RegExp): string {
  let start = end;
  while (start > 0 && char.test(text[start - 1])) {
    start -= 1;
  }
  return text.slice(start, end);
}

// Both name patterns start at the last character and read back, so a long run is read once.
function redactText(text: string): string {
  return text
    .replace(/\bhttps?:\/\/[^\s"']+/gi, redactPath)
    .replace(
      /[a-z0-9+.-]:\/\/([^\s/?#"']+)@/gi,
      (match, login: string, offset: number, whole: string) => {
        const scheme = runBefore(whole, offset + 1, /[a-z0-9+.-]/i);
        return !/[a-z]/i.test(scheme) ||
          (/ssh$/i.test(scheme) && !login.includes(":")) ||
          REFERENCE.test(login)
          ? match
          : `${match[0]}://${PLACEHOLDER}@`;
      },
    )
    .replace(
      /[\w.-]=("[^"]*"|'[^']*'|[^\s&;#"']+)/g,
      (match, value: string, offset: number, whole: string) => {
        const name = runBefore(whole, offset + 1, /[\w.-]/);
        const before = whole[offset - name.length];
        const isParameter = before === "?" || before === "&";
        return !REFERENCE.test(value) &&
          (isSecretName(name) || (isParameter && name === "code"))
          ? `${match[0]}=${PLACEHOLDER}`
          : match;
      },
    )
    .replace(/\bBearer\s+[\w.~+/=-]{8,}/gi, `Bearer ${PLACEHOLDER}`)
    .replace(KNOWN_TOKEN, PLACEHOLDER);
}

function redactHeaders(headers: Json): Json {
  return Object.fromEntries(
    Object.entries(headers).map(([name, value]) => [
      name,
      HARMLESS_HEADERS.has(name.toLowerCase()) && typeof value === "string"
        ? redactText(value)
        : typeof value === "string" && REFERENCE.test(value)
          ? value
          : "",
    ]),
  );
}

function redactBody(value: unknown, name = ""): unknown {
  if (typeof value === "string") {
    return isSecretName(name) && !REFERENCE.test(value) ? "" : redactText(value);
  }
  if (Array.isArray(value)) {
    return value.map((entry) => redactBody(entry, name));
  }
  if (!isObject(value)) {
    return value;
  }
  if (/headers$/i.test(name)) {
    return redactHeaders(value);
  }
  return Object.fromEntries(
    Object.entries(value).map(([key, entry]) => [key, redactBody(entry, key)]),
  );
}

function redactArg(arg: string, flag: string): string {
  if (flag === "--header" || flag === "-H") {
    const [, name, value] = arg.match(/^([^:]+):\s*(.*)$/s) ?? [];
    if (name && !HARMLESS_HEADERS.has(name.trim().toLowerCase())) {
      return REFERENCE.test(value) ? arg : `${name}: ${PLACEHOLDER}`;
    }
  }
  if (/^--?[\w.-]+$/.test(flag) && isSecretName(flag) && !arg.startsWith("-")) {
    return REFERENCE.test(arg) ? arg : PLACEHOLDER;
  }
  const [, name, value] = arg.match(/^(-{0,2}[\w.-]+)=(.*)$/s) ?? [];
  if (name && isSecretName(name)) {
    return REFERENCE.test(value) ? arg : `${name}=${PLACEHOLDER}`;
  }
  if (name?.startsWith("-")) {
    return `${name}=${redactArg(value, name)}`;
  }
  if (/^\s*[{[]/.test(arg)) {
    try {
      const parsed: unknown = JSON.parse(arg);
      const redacted = JSON.stringify(redactBody(parsed, flag));
      return redacted === JSON.stringify(parsed) ? arg : redacted;
    } catch {
      // Not JSON, so it is plain text.
    }
  }
  return redactText(arg);
}

function redactArgs(args: unknown[]): unknown[] {
  return args.map((arg, index) =>
    typeof arg === "string" ? redactArg(arg, String(args[index - 1] ?? "")) : arg,
  );
}

function redactConnection(value: unknown): unknown {
  if (!isObject(value)) {
    return value;
  }
  const output = { ...value };
  for (const key of ["endpoint", "command"]) {
    const text = output[key];
    if (typeof text === "string") {
      output[key] = redactText(text);
    }
  }
  if (Array.isArray(output.args)) {
    output.args = redactArgs(output.args);
  }
  if (isObject(output.extra_headers)) {
    output.extra_headers = redactHeaders(output.extra_headers);
  }
  if (isObject(output.extra_body)) {
    output.extra_body = redactBody(output.extra_body);
  }
  if (isObject(output.inference_parameters)) {
    output.inference_parameters = redactConnection(output.inference_parameters);
  }
  return output;
}

function redactConnections(payload: unknown): unknown {
  if (!isObject(payload) || !isObject(payload.recipe)) {
    return payload;
  }
  const recipe = { ...payload.recipe };
  for (const key of ["model_providers", "model_configs", "mcp_providers"]) {
    const entries = recipe[key];
    if (Array.isArray(entries)) {
      recipe[key] = entries.map(redactConnection);
    }
  }
  if (isObject(recipe.seed_config)) {
    recipe.seed_config = {
      ...recipe.seed_config,
      source: redactConnection(recipe.seed_config.source),
    };
  }
  return { ...payload, recipe };
}

function stripApiKeys(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(stripApiKeys);
  }
  if (!value || typeof value !== "object") {
    return value;
  }
  const output: Record<string, unknown> = {};
  for (const [key, entry] of Object.entries(value)) {
    if (key === "api_key") {
      continue;
    }
    output[key] = stripApiKeys(entry);
  }
  if (output.provider_type === "stdio") {
    delete output.imported;
  }
  if (
    output.provider_type === "stdio" &&
    output.env &&
    typeof output.env === "object" &&
    !Array.isArray(output.env)
  ) {
    output.env = Object.fromEntries(
      Object.keys(output.env as Record<string, unknown>).map((envKey) => [
        envKey,
        "",
      ]),
    );
  }
  return output;
}

function inferHfRepoIdFromPath(pathValue: unknown): string {
  if (typeof pathValue !== "string") {
    return "";
  }
  const parts = pathValue.trim().split("/").filter(Boolean);
  if (parts.length >= 3 && parts[0] === "datasets") {
    return `${parts[1]}/${parts[2]}`;
  }
  if (parts.length >= 2) {
    return `${parts[0]}/${parts[1]}`;
  }
  return "";
}

function sanitizeSeedForShare(payload: unknown): unknown {
  if (!payload || typeof payload !== "object") {
    return payload;
  }
  const root = payload as Record<string, unknown>;
  const recipe =
    root.recipe && typeof root.recipe === "object"
      ? (root.recipe as Record<string, unknown>)
      : null;
  const ui =
    root.ui && typeof root.ui === "object"
      ? (root.ui as Record<string, unknown>)
      : null;

  const seedConfig =
    recipe?.seed_config && typeof recipe.seed_config === "object"
      ? (recipe.seed_config as Record<string, unknown>)
      : null;
  const source =
    seedConfig?.source && typeof seedConfig.source === "object"
      ? (seedConfig.source as Record<string, unknown>)
      : null;

  // Holds raw settings: tokens, commands, local paths.
  delete ui?.unfinished;

  if (source && "token" in source) {
    delete source.token;
  }

  const uiSourceType =
    typeof ui?.seed_source_type === "string" ? ui.seed_source_type : null;
  const sourceType =
    typeof source?.seed_type === "string" ? source.seed_type : null;
  const shouldResetHfState = sourceType === "hf" || uiSourceType === "hf";
  const shouldResetLocalState =
    sourceType === "local" ||
    sourceType === "unstructured" ||
    uiSourceType === "local" ||
    uiSourceType === "unstructured";

  if (shouldResetHfState) {
    const repoId = inferHfRepoIdFromPath(source?.path);
    if (source && "path" in source) {
      source.path = repoId;
    }
    if (ui) {
      ui.seed_columns = [];
      ui.seed_drop_columns = [];
      ui.seed_preview_rows = [];
      delete ui.seed_total_rows;
      ui.local_file_name = "";
      ui.unstructured_upload_uid = "";
      ui.unstructured_file_ids = [];
      ui.unstructured_file_names = [];
      ui.unstructured_file_sizes = [];
    }
  }

  if (shouldResetLocalState) {
    if (source && "path" in source) {
      source.path = "";
    }
    if (source && "paths" in source) {
      source.paths = [];
    }
    if (seedConfig) {
      seedConfig.resolved_paths = [];
    }
    if (ui) {
      ui.seed_columns = [];
      ui.seed_drop_columns = [];
      ui.seed_preview_rows = [];
      delete ui.seed_total_rows;
      ui.local_file_name = "";
      ui.unstructured_upload_uid = "";
      ui.unstructured_file_ids = [];
      ui.unstructured_file_names = [];
      ui.unstructured_file_sizes = [];
    }
  }

  return root;
}

export function recipeForSharing(payload: unknown): unknown {
  return sanitizeSeedForShare(stripApiKeys(redactConnections(payload)));
}
