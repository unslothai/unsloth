import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

test("preset persona persistence and UI wiring are present across chat settings files", () => {
  const apiSource = readFileSync(
    new URL("../src/features/chat/api/chat-settings-api.ts", import.meta.url),
    "utf8",
  );
  const policySource = readFileSync(
    new URL("../src/features/chat/presets/preset-policy.ts", import.meta.url),
    "utf8",
  );
  const storageSource = readFileSync(
    new URL("../src/features/chat/utils/chat-settings-storage.ts", import.meta.url),
    "utf8",
  );
  const sheetSource = readFileSync(
    new URL("../src/features/chat/chat-settings-sheet.tsx", import.meta.url),
    "utf8",
  );
  const badgeSource = readFileSync(
    new URL("../src/components/assistant-ui/message-response-details-sheet.tsx", import.meta.url),
    "utf8",
  );

  assert.match(apiSource, /avatarDataUrl\?:\s*string/);
  assert.match(apiSource, /displayName\?:\s*string/);
  assert.match(policySource, /avatarDataUrl/);
  assert.match(policySource, /displayName/);
  assert.match(storageSource, /avatarDataUrl/);
  assert.match(storageSource, /displayName/);
  assert.match(sheetSource, /label="Persona"/);
  assert.match(badgeSource, /activePersonaAvatarDataUrl/);
  assert.match(badgeSource, /activePersonaDisplayName/);
});

test("preset persona guards async upload races, bounds sizes, and snapshots per message", () => {
  const sheet = readFileSync(
    new URL("../src/features/chat/chat-settings-sheet.tsx", import.meta.url),
    "utf8",
  );
  const adapter = readFileSync(
    new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url),
    "utf8",
  );
  const badge = readFileSync(
    new URL("../src/components/assistant-ui/message-response-details-sheet.tsx", import.meta.url),
    "utf8",
  );
  assert.match(sheet, /personaUploadGenRef/);
  assert.match(sheet, /maxLength=\{120\}/);
  assert.match(adapter, /personaAvatarDataUrl/);
  assert.match(badge, /responseDetails\.personaDisplayName/);
});

test("preset persona snapshots across queued runs, durable recovery, and preset reapplication", () => {
  const queuedSrc = readFileSync(
    new URL("../src/features/chat/utils/queued-chat-run-settings.ts", import.meta.url),
    "utf8",
  );
  assert.match(queuedSrc, /"activePersonaAvatarDataUrl"/);
  assert.match(queuedSrc, /"activePersonaDisplayName"/);

  const recoverySrc = readFileSync(
    new URL("../src/features/chat/utils/chat-generation-recovery.ts", import.meta.url),
    "utf8",
  );
  assert.match(recoverySrc, /personaAvatarDataUrl/);
  assert.match(recoverySrc, /personaDisplayName/);

  const adapterSrc = readFileSync(
    new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url),
    "utf8",
  );
  assert.match(adapterSrc, /turnPersonaCustom/);
  assert.match(adapterSrc, /runtime\.activePersonaAvatarDataUrl/);

  const storeSrc = readFileSync(
    new URL("../src/features/chat/stores/chat-runtime-store.ts", import.meta.url),
    "utf8",
  );
  assert.match(storeSrc, /setActivePersona:[\s\S]*?queuedSettingsEpoch:\s*state\.queuedSettingsEpoch\s*\+\s*1/);

  const sheetSrc = readFileSync(
    new URL("../src/features/chat/chat-settings-sheet.tsx", import.meta.url),
    "utf8",
  );
  assert.match(sheetSrc, /id="persona-display-name"[\s\S]*?disabled=\{!settingsHydrated\}/);
});
