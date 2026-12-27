// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { getAuthSessionEpoch } from "@/features/auth";
import { notifyChatHistoryUpdated } from "@/features/chat/api/chat-api";
import { parseExternalModelId } from "@/features/chat/external-providers";
import { providerSupportsBuiltinWebFetch } from "@/features/chat/provider-capabilities";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { useExternalProvidersStore } from "@/features/chat/stores/external-providers-store";
import { modelThinking } from "@/features/chat/thinking-levels";
import { writeBranchHead } from "@/features/chat/utils/branch-head";
import { useT } from "@/i18n";
import { errorMessage } from "@/lib/error-message";
import { createNavigationNonce } from "@/lib/navigation-nonce";
import { downloadBlobStreaming, isDownloadCancelled } from "@/lib/native-files";
import { openFilePicker } from "@/lib/open-file-picker";
import { toast } from "@/lib/toast";
import { useNavigate } from "@tanstack/react-router";
import { useCallback, useRef, useState } from "react";
import { ownAnsweringModel } from "./answering-model";
import * as charactersApi from "./api";
import { resolvePersona } from "./persona";
import { clipField, MAX_FIELD_CHARS } from "./draft";
import { applyMacros, applyNameMacros } from "./prompt/macros";
import { useCharactersStore } from "./store";
import { queueTemporaryCharacterChat } from "./temporary-chat";
import type { Character, Persona } from "./types";

type T = ReturnType<typeof useT>;

async function characterChatInput(characterIds: string[]) {
  const store = useCharactersStore.getState();
  // Not swallowed: unloaded personas would address stored greetings to the account.
  if (store.personasStatus !== "ready") await store.refreshPersonas();
  const persona = resolvePersona(null, useCharactersStore.getState().personas);
  const missing = [...new Set(characterIds)].filter((id) => !useCharactersStore.getState().characters[id]);
  for (const full of await Promise.all(missing.map((id) => charactersApi.getCharacter(id).catch(() => null)))) {
    if (full) useCharactersStore.getState().upsert(full);
  }
  // Macros resolve here with the user's clock and locale, once, so history never rerolls.
  const { characters } = useCharactersStore.getState();
  const cast = [...new Set(characterIds)].map((id) => characters[id]).filter((c): c is Character => Boolean(c));
  const group = cast.map((c) => c.name);
  const now = new Date();
  const groupOnly = await Promise.all(
    cast.map((c) =>
      cast.length > 1
        ? charactersApi.getCharacter(c.id).then((full) => full.groupOnlyGreetings ?? [], () => [])
        : [],
    ),
  );
  const greetings = Object.fromEntries(
    cast.map((c, i) => [
      c.id,
      [c.firstMes, ...c.alternateGreetings, ...groupOnly[i]].map((text) =>
        clipField(applyMacros(text, { char: c.name, user: persona.name || "User", group, now, limit: MAX_FIELD_CHARS })),
      ),
    ]),
  );
  // Send the selected model's levels: the server only knows the model it has loaded, not a connection's.
  const runtime = useChatRuntimeStore.getState();
  const thinking = runtime.params.checkpoint ? modelThinking(runtime) : null;
  // Not the selected model: that can still be the one of the saved chat being left.
  const { modelId, ggufVariant } = runtime.newChatModel;
  const newChat = { ...runtime, activeGgufVariant: ggufVariant, params: { ...runtime.params, checkpoint: modelId } };
  const connection = parseExternalModelId(ownAnsweringModel(cast[0], newChat)?.id ?? modelId);
  const provider = useExternalProvidersStore.getState().providers.find(({ id }) => id === connection?.providerId);
  return {
    characterIds,
    reasoningLevels: thinking?.thinks && thinking.levels.length > 0 ? [...thinking.levels] : undefined,
    searchOpensLinks: !providerSupportsBuiltinWebFetch(provider?.providerType),
    personaId: persona.id,
    userName: persona.name,
    greetings,
  };
}

export async function startCharacterChat(
  characterIds: string[],
  options: { projectId?: string | null } = {},
): Promise<string> {
  const input = await characterChatInput(characterIds);
  const created = await charactersApi.createCharacterChat({ ...input, projectId: options.projectId ?? null });
  const store = useCharactersStore.getState();
  writeBranchHead(created.threadId, created.headId);
  for (const id of characterIds) {
    const character = useCharactersStore.getState().characters[id];
    if (character) store.upsert({ ...character, lastChatAt: Date.now(), chatCount: character.chatCount + 1 });
  }
  store.setScene(created.scene);
  notifyChatHistoryUpdated();
  return created.threadId;
}

async function startTemporaryCharacterChat(characterIds: string[]): Promise<string> {
  const chat = await charactersApi.createTemporaryCharacterChat(await characterChatInput(characterIds));
  const nonce = createNavigationNonce();
  queueTemporaryCharacterChat(nonce, chat);
  const runtime = useChatRuntimeStore.getState();
  runtime.setActiveThreadId(null);
  runtime.setActiveProjectId(null);
  return nonce;
}

interface OpenChatOptions {
  projectId?: string | null;
  temporary?: boolean;
}

export function useOpenCharacterChat(): {
  open: (characterIds: string[], options?: OpenChatOptions) => Promise<boolean>;
  starting: boolean;
} {
  const t = useT();
  const navigate = useNavigate();
  const [starting, setStarting] = useState(false);
  const busy = useRef(false);
  const open = useCallback(
    async (characterIds: string[], options?: OpenChatOptions) => {
      if (busy.current) return false;
      busy.current = true;
      setStarting(true);
      try {
        const search = options?.temporary
          ? { new: await startTemporaryCharacterChat(characterIds) }
          : { thread: await startCharacterChat(characterIds, options) };
        void navigate({ to: "/chat", search });
        return true;
      } catch (error) {
        toast.error(t("characters.chat.startFailed"), { description: errorMessage(error) });
        return false;
      } finally {
        busy.current = false;
        setStarting(false);
      }
    },
    [navigate, t],
  );
  return { open, starting };
}

export const CARD_EXTENSIONS = ".png,.json,.charx";
const CARD_ACCEPT = `${CARD_EXTENSIONS},image/png,application/json`;

/** Needs user activation: call from a click. */
export function pickCardFiles(t: T): void {
  openFilePicker(CARD_ACCEPT, (files) => void importCards(files, t));
}

export async function importCards(files: File[], t: T): Promise<Character[]> {
  const imported: Character[] = [];
  // An account switch mid-batch must not import into, or show in, the other account.
  const epoch = getAuthSessionEpoch();
  for (const file of files) {
    if (getAuthSessionEpoch() !== epoch) break;
    const toastId = toast.loading(t("characters.importing", { name: file.name }));
    try {
      const result = await charactersApi.importCharacterFile(file, file.name);
      if (getAuthSessionEpoch() !== epoch) {
        toast.dismiss(toastId);
        break;
      }
      useCharactersStore.getState().upsert(result.character);
      imported.push(result.character);
      if (result.warnings.length) {
        toast.warning(t("characters.importedWithWarnings", { name: result.character.name }), {
          id: toastId,
          description: result.warnings.join(" "),
        });
      } else {
        toast.success(t("characters.imported", { name: result.character.name }), { id: toastId });
      }
    } catch (error) {
      toast.error(t("characters.importFailed", { name: file.name }), {
        id: toastId,
        description: errorMessage(error),
      });
    }
  }
  if (imported.length > 1 && getAuthSessionEpoch() === epoch) {
    toast.success(t("characters.importedMany", { count: imported.length }));
  }
  return imported;
}

export async function exportCharacter(character: Character, format: "png" | "json", t: T): Promise<void> {
  try {
    const { blob, filename } = await charactersApi.exportCharacter(character.id, format);
    await downloadBlobStreaming(blob, filename);
    toast.success(t("characters.exported", { name: filename }));
  } catch (error) {
    if (isDownloadCancelled(error)) return;
    toast.error(t("characters.exportFailed"), { description: errorMessage(error) });
  }
}

export async function duplicateCharacter(character: Character, t: T): Promise<Character | null> {
  try {
    const copy = await charactersApi.duplicateCharacter(character.id);
    useCharactersStore.getState().upsert(copy);
    toast.success(t("characters.duplicated", { name: copy.name }));
    return copy;
  } catch (error) {
    toast.error(t("characters.duplicateFailed"), { description: errorMessage(error) });
    return null;
  }
}

export function pickReplacementCard(character: Character, t: T): void {
  openFilePicker(CARD_ACCEPT, (files) => {
    const file = files[0];
    if (file) void replaceFromCard(character, file, t);
  });
}

async function replaceFromCard(character: Character, file: File, t: T): Promise<void> {
  const epoch = getAuthSessionEpoch();
  const toastId = toast.loading(t("characters.importing", { name: file.name }));
  try {
    const result = await charactersApi.replaceCharacterFromFile(character.id, file, file.name);
    if (getAuthSessionEpoch() !== epoch) {
      toast.dismiss(toastId);
      return;
    }
    useCharactersStore.getState().upsert(result.character);
    const message = t("characters.replaced", { name: result.character.name });
    if (result.warnings.length) {
      toast.warning(message, { id: toastId, description: result.warnings.join(" ") });
    } else {
      toast.success(message, { id: toastId });
    }
  } catch (error) {
    toast.error(t("characters.replaceFailed"), { id: toastId, description: errorMessage(error) });
  }
}

export async function makePersonaFromCharacter(character: Character, t: T): Promise<void> {
  // An account switch mid-way must not add this persona to the next session's list.
  const epoch = getAuthSessionEpoch();
  const sameSession = () => getAuthSessionEpoch() === epoch;
  try {
    const store = useCharactersStore.getState();
    if (store.personasStatus !== "ready") {
      await store.refreshPersonas();
      if (!sameSession()) return;
    }
    const payload = {
      name: character.name,
      // A persona's {{user}} is itself and {{char}} the partner, the reverse of the card.
      description: applyNameMacros(
        character.description.replace(/<(?:BOT|CHAR)>/gi, "{{char}}").replace(/<USER>/gi, "{{user}}"),
        "{{user}}",
        "{{char}}",
      ),
      isDefault: true,
    };
    const normalizedName = character.name.trim().toLowerCase();
    const existing = useCharactersStore
      .getState()
      .personas.find((p) => p.name.trim().toLowerCase() === normalizedName);
    const persona = existing
      ? await charactersApi.updatePersona(existing.id, payload)
      : await charactersApi.createPersona(payload);
    if (!sameSession()) return;
    useCharactersStore.getState().upsertPersona(persona);
    if (character.hasAvatar) {
      try {
        const picture = await charactersApi.fetchAvatar("character", character.id, character.avatarRev);
        if (!sameSession()) return;
        const withPicture = await charactersApi.uploadPersonaAvatar(persona.id, picture);
        if (!sameSession()) return;
        useCharactersStore.getState().upsertPersona(withPicture);
      } catch {
      }
    }
    toast.success(t("characters.madePersona", { name: persona.name }));
  } catch (error) {
    if (!sameSession()) return;
    toast.error(t("characters.makePersonaFailed"), { description: errorMessage(error) });
  }
}

export async function deleteCharacter(character: Character, t: T): Promise<boolean> {
  try {
    await charactersApi.deleteCharacter(character.id);
    useCharactersStore.getState().remove(character.id);
    toast.success(t("characters.deleted", { name: character.name }));
    notifyChatHistoryUpdated();
    return true;
  } catch (error) {
    toast.error(t("characters.deleteFailed"), { description: errorMessage(error) });
    return false;
  }
}

export async function deleteCharacters(characters: readonly Character[], t: T): Promise<string[]> {
  const deleted: string[] = [];
  let failure: unknown = null;
  for (const character of characters) {
    try {
      await charactersApi.deleteCharacter(character.id);
      useCharactersStore.getState().remove(character.id);
      deleted.push(character.id);
    } catch (error) {
      failure ??= error;
    }
  }
  if (deleted.length > 0) {
    toast.success(
      deleted.length === 1
        ? t("characters.deleted", { name: characters.find((c) => c.id === deleted[0])?.name ?? "" })
        : t("characters.deletedMany", { count: deleted.length }),
    );
    notifyChatHistoryUpdated();
  }
  if (failure) toast.error(t("characters.deleteFailed"), { description: errorMessage(failure) });
  return deleted;
}

export async function toggleFavorite(character: Character): Promise<void> {
  const store = useCharactersStore.getState();
  store.upsert({ ...character, favorite: !character.favorite });
  try {
    store.upsert(await charactersApi.updateCharacter(character.id, { favorite: !character.favorite }));
  } catch (error) {
    store.upsert(character);
    toast.error(errorMessage(error));
  }
}

export async function makeDefaultPersona(persona: Persona): Promise<void> {
  const store = useCharactersStore.getState();
  try {
    store.upsertPersona(await charactersApi.updatePersona(persona.id, { isDefault: true }));
    await store.refreshPersonas();
  } catch (error) {
    toast.error(errorMessage(error));
  }
}

export async function deletePersona(persona: Persona): Promise<void> {
  const store = useCharactersStore.getState();
  try {
    await charactersApi.deletePersona(persona.id);
    store.removePersona(persona.id);
    await store.refreshPersonas();
  } catch (error) {
    toast.error(errorMessage(error));
  }
}
