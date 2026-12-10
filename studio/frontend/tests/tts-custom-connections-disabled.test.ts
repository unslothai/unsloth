// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-27: provide a stable local target generation to the refresh fixture.

// "Enable connections" is frontend-only, so the request guard is the whole enforcement.

import assert from "node:assert/strict";
import test from "node:test";

import * as speechText from "../src/features/chat/voice/speech-text.ts";
import * as ttsChunkPlan from "../src/features/chat/voice/tts-chunk-plan.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

import { readSrc } from "./helpers/kit.ts";

type Adapter = {
  StudioSpeechSynthesisAdapter: new () => { speak: (text: string) => unknown };
  generateCustomTtsAudio: (
    text: string,
    signal?: AbortSignal,
    voiceName?: string,
    override?: { providerId?: string; providerModel?: string; providerInstructions?: string },
  ) => Promise<string>;
};

type AuthApi = {
  authFetch: (
    input: string,
    init?: RequestInit,
    options?: { beforeRetry?: () => void },
  ) => Promise<Response>;
};

type StubProvider = {
  id: string;
  hasApiKey: boolean;
  baseUrl?: string;
  providerType?: string;
  backendProviderType?: string;
  updatedAt?: number;
};

function load(
  connectionsEnabled: boolean,
  {
    providers = [{ id: "conn-1", hasApiKey: true }],
    legacyKey = "",
    voice = "af_sky",
    encrypt = async (key: string) => `enc(${key})`,
    beforeAuthenticatedRetry,
    toSpeech = (text: string) => text,
  }: {
    providers?: StubProvider[];
    legacyKey?: string;
    voice?: string;
    encrypt?: (key: string) => Promise<string>;
    beforeAuthenticatedRetry?: () => void;
    toSpeech?: (text: string) => string;
  } = {},
): {
  adapter: Adapter;
  posted: string[];
  clearedProviderIds: string[];
  setConnectionsEnabled: (enabled: boolean) => void;
  setProviders: (providers: StubProvider[]) => void;
} {
  const posted: string[] = [];
  const clearedProviderIds: string[] = [];
  let currentConnectionsEnabled = connectionsEnabled;
  let currentProviders = providers;
  const adapter = loadWithStubs<Adapter>(
    new URL(
      "../src/features/chat/adapters/studio-speech-synthesis-adapter.ts",
      import.meta.url,
    ),
    {
      "@/features/auth": {
        authFetch: async (
          input: string,
          init: { body: string },
          options?: { beforeRetry?: () => void },
        ) => {
          // The Unsloth Studio engine first lists the loaded models; it is not a speech request.
          if (input === "/api/inference/loaded-models") {
            return { ok: true, json: async () => ({ data: [] }) };
          }
          if (beforeAuthenticatedRetry) {
            beforeAuthenticatedRetry();
            options?.beforeRetry?.();
          }
          posted.push(init.body);
          return {
            ok: true,
            headers: { get: () => "audio/wav" },
            arrayBuffer: async () => new Uint8Array([1, 2, 3]).buffer,
          };
        },
      },
      // The Unsloth Studio engine's model lookup.
      "@/lib/format-fastapi-error": { formatApiErrorBody: () => null },
      "../../settings/api/openai-model-catalog": {
        audioModelsFromCatalog: () => [],
        builtinVoiceFor: () => "",
        loadedSpeechModelId: () => null,
      },
      "../search-images/search-images": {
        stripSearchImageTokens: (text: string) => text,
      },
      "../voice/speech-text": speechText,
      "../voice/linux-system-voice": { canProbeLinuxVoice: () => false },
      "../voice/speech-routing": { routeSpeech: () => null, speechIsAutomatic: () => false },
      "../voice/read-aloud-selection": { takeReadSelection: () => null },
      "../voice/speech-model-loader": { ensureSpeechModel: async () => "", SpeechModelNotLoadedError: class extends Error {} },
      "../voice/tts-chunk-plan": ttsChunkPlan,
      "../utils/speech-text": {
        markdownToSpeechText: toSpeech,
      },
      "../stores/external-providers-store": {
        useExternalProvidersStore: {
          getState: () => ({
            connectionsEnabled: currentConnectionsEnabled,
            providers: currentProviders,
          }),
        },
      },
      "../api/providers-api": {
        encryptProviderApiKey: encrypt,
      },
      "../external-providers": {
        getExternalProviderApiKey: () => legacyKey,
      },
      "@/features/settings/stores/voice-settings-store": {
        useVoiceSettingsStore: {
          getState: () => ({
            ttsProviderId: "conn-1",
            ttsProviderModel: "kokoro",
            ttsProviderVoice: voice,
            setTtsProviderId: (value: string) => clearedProviderIds.push(value),
          }),
        },
      },
      "@/lib/toast": { toast: { error: () => {} } },
      "@/features/audio/audio-workspace-constants": { TTS_MAX_TOKENS: 8192 },
    },
  );
  return {
    adapter,
    posted,
    clearedProviderIds,
    setConnectionsEnabled: (enabled) => {
      currentConnectionsEnabled = enabled;
    },
    setProviders: (nextProviders) => {
      currentProviders = nextProviders;
    },
  };
}

Object.assign(globalThis, {
  URL: Object.assign(URL, { createObjectURL: () => "blob:tts" }),
});

test("custom TTS sends nothing once connections are switched off", async () => {
  const { adapter, posted } = load(false);
  await assert.rejects(
    adapter.generateCustomTtsAudio("secret assistant reply"),
    /Connections are disabled/,
  );
  assert.deepEqual(posted, []);
});

test("custom TTS still reaches the saved connection while connections are on", async () => {
  const { adapter, posted } = load(true);
  assert.equal(await adapter.generateCustomTtsAudio("hello"), "blob:tts");
  assert.equal(posted.length, 1);
  assert.deepEqual(JSON.parse(posted[0]), {
    input: "hello",
    provider_id: "conn-1",
    model: "kokoro",
    voice: "af_sky",
  });
});

test("custom TTS defaults a blank voice for strict OpenAI-compatible endpoints", async () => {
  const { adapter, posted } = load(true, { voice: "  " });
  await adapter.generateCustomTtsAudio("hello");
  assert.equal(JSON.parse(posted[0]).voice, "alloy");
});

test("read-aloud sends the speech text, not the markdown source (#12547)", async () => {
  const { adapter, posted } = load(true, {
    toSpeech: (text) => `Spoken ${text.replaceAll("*", "")}`,
  });
  new adapter.StudioSpeechSynthesisAdapter().speak("**Done.**");
  // The model lookup adds a request before the speech one.
  for (let i = 0; i < 20 && posted.length === 0; i++) {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  assert.equal(JSON.parse(posted[0]).messages[0].content, "Spoken Done.");
});

test("custom TTS rejects a deleted provider even when Voice settings is unmounted", async () => {
  const { adapter, posted, clearedProviderIds } = load(true, { providers: [] });
  await assert.rejects(
    adapter.generateCustomTtsAudio("must stay local"),
    /connection.*no longer exists/i,
  );
  assert.deepEqual(posted, []);
  assert.deepEqual(clearedProviderIds, [""]);
});

test("custom TTS rechecks the global switch after legacy-key encryption", async () => {
  let releaseEncryption: ((value: string) => void) | undefined;
  const encryption = new Promise<string>((resolve) => {
    releaseEncryption = resolve;
  });
  const { adapter, posted, setConnectionsEnabled } = load(true, {
    providers: [{ id: "conn-1", hasApiKey: false }],
    legacyKey: "sk-legacy",
    encrypt: async () => encryption,
  });

  const pending = adapter.generateCustomTtsAudio("secret assistant reply");
  await Promise.resolve();
  setConnectionsEnabled(false);
  releaseEncryption?.("enc(sk-legacy)");

  await assert.rejects(pending, /Connections are disabled/);
  assert.deepEqual(posted, []);
});

test("custom TTS does not send a captured legacy key after the connection changes", async () => {
  let releaseEncryption: ((value: string) => void) | undefined;
  const encryption = new Promise<string>((resolve) => {
    releaseEncryption = resolve;
  });
  const { adapter, posted, setProviders } = load(true, {
    providers: [
      {
        id: "conn-1",
        hasApiKey: false,
        baseUrl: "https://old-tts.example/v1",
        providerType: "custom",
        backendProviderType: "custom",
        updatedAt: 1,
      },
    ],
    legacyKey: "sk-legacy",
    encrypt: async () => encryption,
  });

  const pending = adapter.generateCustomTtsAudio("secret assistant reply");
  await Promise.resolve();
  setProviders([
    {
      id: "conn-1",
      hasApiKey: true,
      baseUrl: "https://new-tts.example/v1",
      providerType: "custom",
      backendProviderType: "custom",
      updatedAt: 2,
    },
  ]);
  releaseEncryption?.("enc(sk-legacy)");

  await assert.rejects(pending, /connection changed/i);
  assert.deepEqual(posted, []);
});

test("custom TTS rechecks the connection switch before an authenticated retry", async () => {
  let disableConnections = () => {};
  const loaded = load(true, {
    beforeAuthenticatedRetry: () => disableConnections(),
  });
  disableConnections = () => loaded.setConnectionsEnabled(false);

  await assert.rejects(
    loaded.adapter.generateCustomTtsAudio("secret assistant reply"),
    /Connections are disabled/,
  );
  assert.deepEqual(loaded.posted, []);
});

test("authFetch invokes its policy guard after refresh and before retry", async () => {
  let accessToken: string | null = "expired-access";
  let refreshToken: string | null = "refresh-token";
  const fetched: string[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input) => {
    const url = String(input);
    fetched.push(url);
    if (url === "/api/auth/refresh") {
      return new Response(
        JSON.stringify({
          access_token: "fresh-access",
          refresh_token: "fresh-refresh",
          must_change_password: false,
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    }
    return new Response(null, { status: fetched.length === 1 ? 401 : 200 });
  };

  try {
    const authApi = loadWithStubs<AuthApi>(
      new URL("../src/features/auth/api.ts", import.meta.url),
      {
        "@/lib/api-base": {
          apiUrl: (path: string) => path,
          getApiTarget: () => ({ kind: "local", port: 0 }),
          getApiTargetGeneration: () => 0,
          isTauri: false,
        },
        "@/lib/account-transition": { accountTransitionPending: () => false },
        "./session": {
          clearAuthTokens: () => {
            accessToken = null;
            refreshToken = null;
          },
          getAuthSessionMark: () => "session",
          getAuthToken: () => accessToken,
          getRefreshToken: () => refreshToken,
          mustChangePassword: () => false,
          setMustChangePassword: () => {},
          storeAuthTokens: (access: string, refresh: string) => {
            accessToken = access;
            refreshToken = refresh;
          },
        },
      },
    );

    await assert.rejects(
      authApi.authFetch(
        "/api/inference/audio/speech",
        { method: "POST" },
        {
          beforeRetry: () => {
            throw new Error("Connections are disabled");
          },
        },
      ),
      /Connections are disabled/,
    );
    assert.deepEqual(fetched, [
      "/api/inference/audio/speech",
      "/api/auth/refresh",
    ]);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

// A failed key migration leaves the connection selectable on the retained key.
test("custom TTS forwards a retained legacy key when the connection has none saved", async () => {
  const { adapter, posted } = load(true, {
    providers: [
      {
        id: "conn-1",
        hasApiKey: false,
        baseUrl: "https://tts.example/v1",
      },
    ],
    legacyKey: "sk-legacy",
  });
  await adapter.generateCustomTtsAudio("hello");
  assert.deepEqual(JSON.parse(posted[0]), {
    input: "hello",
    provider_id: "conn-1",
    provider_base_url: "https://tts.example/v1",
    model: "kokoro",
    voice: "af_sky",
    encrypted_api_key: "enc(sk-legacy)",
  });
});

test("custom TTS sends no key when the connection already has one saved", async () => {
  const { adapter, posted } = load(true, {
    providers: [{ id: "conn-1", hasApiKey: true }],
    legacyKey: "sk-legacy",
  });
  await adapter.generateCustomTtsAudio("hello");
  assert.equal("encrypted_api_key" in JSON.parse(posted[0]), false);
});

// A deleted connection must not leave a stale ttsProviderId posted on every read aloud.
test("the custom TTS selection is dropped when its connection disappears", () => {
  const voiceTab = readSrc("features/settings/tabs/voice-tab.tsx");
  assert.match(
    voiceTab,
    /if \(ttsProviderId && !hasSelectedTtsConnection\) \{\s*setTtsProviderId\(""\);/,
  );
  assert.match(
    voiceTab,
    /value=\{hasSelectedTtsConnection \? ttsProviderId : ""\}/,
  );
});

test("a character's own connection, model and style reach the speech request (#23595)", async () => {
  const { adapter, posted } = load(true, {
    providers: [{ id: "conn-1", hasApiKey: true }, { id: "macbook", hasApiKey: true }],
  });
  await adapter.generateCustomTtsAudio("hello", undefined, "", {
    providerId: "macbook",
    providerModel: "Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF",
    providerInstructions: " Warm and slow. ",
  });
  // The Settings voice (af_sky) belongs to the Settings connection, so it is not sent elsewhere.
  assert.deepEqual(JSON.parse(posted[0]), {
    input: "hello",
    provider_id: "macbook",
    model: "Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF",
    voice: "alloy",
    instructions: "Warm and slow.",
  });
});

test("a character on the Settings connection keeps its model and voice unless it picks its own", async () => {
  const { adapter, posted } = load(true);
  await adapter.generateCustomTtsAudio("hello", undefined, "nova", { providerInstructions: "Calm." });
  assert.deepEqual(JSON.parse(posted[0]), {
    input: "hello",
    provider_id: "conn-1",
    model: "kokoro",
    voice: "nova",
    instructions: "Calm.",
  });
});

test("a character's connection without a model, or one that was removed, fails without touching Settings", async () => {
  const { adapter, posted, clearedProviderIds } = load(true, {
    providers: [{ id: "conn-1", hasApiKey: true }, { id: "macbook", hasApiKey: true }],
  });
  await assert.rejects(
    adapter.generateCustomTtsAudio("hello", undefined, "", { providerId: "macbook" }),
    /This character's connection has no speech model/,
  );
  await assert.rejects(
    adapter.generateCustomTtsAudio("hello", undefined, "", { providerId: "gone", providerModel: "kokoro" }),
    /This character's connection no longer exists/,
  );
  assert.deepEqual(posted, []);
  assert.deepEqual(clearedProviderIds, []);
});
