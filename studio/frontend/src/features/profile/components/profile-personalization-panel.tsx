// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { publicAssetUrl } from "@/components/mascot-img";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { getAuthToken } from "@/features/auth";
import {
  imeOwnsInputKeydown,
  inputImeHandlers,
  newInputImeState,
} from "@/features/chat/utils/composer-preferences";
import { cn } from "@/lib/utils";
import { useT } from "@/i18n";
import { toastError, toastSuccess } from "@/shared/toast";
import {
  Edit03Icon,
  ImageIcon,
  PlusSignIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, useState } from "react";
import { SLOTH_AVATARS } from "../sloth-avatars";
import { loginDisplayName } from "../hooks/use-effective-profile";
import { decodeJwtSubject } from "../utils/jwt-subject";
import { resizeImageFileToDataUrl } from "../utils/resize-image-file";
import {
  PROFILE_TEXT_MAX_LENGTH,
  useUserProfileStore,
} from "../stores/user-profile-store";
import { AvatarShapeToggle } from "./avatar-shape-toggle";
import { UserAvatar } from "./user-avatar";

const PROFILE_STORAGE_KEY = "unsloth_user_profile";
const SLOTH_NAME = /^large\s+/i;
const PNG_SUFFIX = /\.png$/i;
const TILE =
  "relative flex aspect-square items-center justify-center overflow-hidden rounded-[22%] bg-muted transition-colors hover:bg-nav-surface-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring";
const SELECTED = "ring-2 ring-ring-strong ring-inset";

function readPersistedProfile(): {
  displayName: string;
  nickname: string;
  avatarDataUrl: string | null;
} | null {
  try {
    const raw = window.localStorage.getItem(PROFILE_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as unknown;
    if (!parsed || typeof parsed !== "object") return null;

    const maybeState =
      "state" in parsed ? (parsed as { state?: unknown }).state : parsed;
    if (!maybeState || typeof maybeState !== "object") return null;
    const state = maybeState as {
      displayName?: unknown;
      nickname?: unknown;
      avatarDataUrl?: unknown;
    };

    return {
      displayName:
        typeof state.displayName === "string" ? state.displayName : "",
      nickname: typeof state.nickname === "string" ? state.nickname : "",
      avatarDataUrl:
        typeof state.avatarDataUrl === "string" ? state.avatarDataUrl : null,
    };
  } catch {
    return null;
  }
}

export function ProfilePersonalizationPanel() {
  const t = useT();
  const displayName = useUserProfileStore((s) => s.displayName);
  const nickname = useUserProfileStore((s) => s.nickname);
  const avatarDataUrl = useUserProfileStore((s) => s.avatarDataUrl);
  const setDisplayName = useUserProfileStore((s) => s.setDisplayName);
  const setNickname = useUserProfileStore((s) => s.setNickname);
  const setAvatarDataUrl = useUserProfileStore((s) => s.setAvatarDataUrl);
  const avatarShape = useUserProfileStore((s) => s.avatarShape);
  const setAvatarShape = useUserProfileStore((s) => s.setAvatarShape);

  const [imageError, setImageError] = useState<string | null>(null);
  const [draftName, setDraftName] = useState(displayName);
  const [draftNickname, setDraftNickname] = useState(nickname);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [editingName, setEditingName] = useState(false);
  // Set by a cancel so the field's unmount blur doesn't save the discarded draft.
  const nameEditCancelled = useRef(false);
  const nameImeRef = useRef(newInputImeState());
  const nameIme = inputImeHandlers(nameImeRef.current);
  const cancelNameEdit = () => {
    nameEditCancelled.current = true;
    setDraftName(displayName);
    setEditingName(false);
  };
  const fileInputRef = useRef<HTMLInputElement>(null);
  const lastDisplayNameRef = useRef(displayName);
  const lastNicknameRef = useRef(nickname);

  const sessionSub = decodeJwtSubject(getAuthToken()) ?? "";
  const loginName = loginDisplayName(sessionSub);
  const previewName = draftName.trim() || loginName || "Unsloth";

  useEffect(() => {
    const previous = lastDisplayNameRef.current;
    lastDisplayNameRef.current = displayName;
    setDraftName((draft) => (draft === previous ? displayName : draft));
  }, [displayName]);

  useEffect(() => {
    const previous = lastNicknameRef.current;
    lastNicknameRef.current = nickname;
    setDraftNickname((draft) => (draft === previous ? nickname : draft));
  }, [nickname]);

  const saveName = () => {
    const trimmed = draftName.trim();
    if (trimmed !== draftName) setDraftName(trimmed);
    if (trimmed !== displayName) {
      setDisplayName(trimmed);
      const persisted = readPersistedProfile();
      if (persisted && persisted.displayName === trimmed) {
        toastSuccess(t("settings.profile.nameSaved"));
      } else {
        toastError(
          t("settings.profile.namePersistErrorTitle"),
          t("settings.profile.namePersistErrorDescription"),
        );
      }
    }
  };

  const saveNickname = () => {
    const trimmed = draftNickname.trim();
    if (trimmed !== draftNickname) setDraftNickname(trimmed);
    if (trimmed !== nickname) {
      setNickname(trimmed);
      const persisted = readPersistedProfile();
      if (persisted && persisted.nickname === trimmed) {
        toastSuccess(t("settings.profile.nicknameSaved"));
      } else {
        toastError(
          t("settings.profile.namePersistErrorTitle"),
          t("settings.profile.namePersistErrorDescription"),
        );
      }
    }
  };

  // Escape unmounts without a blur, so commit drafts on the way out; saves no-op when unchanged.
  const flushDrafts = useRef<() => void>(() => {});
  useEffect(() => {
    flushDrafts.current = () => {
      saveName();
      saveNickname();
    };
  });
  useEffect(() => () => flushDrafts.current(), []);

  const applyAvatar = (value: string | null) => {
    setAvatarDataUrl(value);
    const persisted = readPersistedProfile();
    if (persisted && persisted.avatarDataUrl === value) {
      toastSuccess(t("settings.profile.photoUpdated"));
    } else {
      toastError(
        t("settings.profile.photoPersistErrorTitle"),
        t("settings.profile.photoPersistErrorDescription"),
      );
    }
  };

  const onPickFile = async (file: File | undefined) => {
    if (!file) return;
    setImageError(null);
    try {
      applyAvatar(await resizeImageFileToDataUrl(file));
    } catch (e) {
      const message =
        e instanceof Error ? e.message : t("settings.profile.imageUseError");
      setImageError(message);
      toastError(t("settings.profile.photoUpdateErrorTitle"), message);
    }
  };

  // The avatar store write re-renders widely, so mark the pick locally first and commit next frame.
  // Boxed because null is a valid pick.
  const [pendingAvatar, setPendingAvatar] = useState<{
    value: string | null;
  } | null>(null);
  const shownAvatar = pendingAvatar ? pendingAvatar.value : avatarDataUrl;

  useEffect(() => {
    if (pendingAvatar && avatarDataUrl === pendingAvatar.value) {
      setPendingAvatar(null);
    }
  }, [avatarDataUrl, pendingAvatar]);

  const slothUrls = SLOTH_AVATARS.map((path) => publicAssetUrl(path));
  const uploaded = shownAvatar !== null && !slothUrls.includes(shownAvatar) ? shownAvatar : null;

  const pickAvatarValue = (value: string | null) => {
    setImageError(null);
    setPendingAvatar({ value });
    requestAnimationFrame(() => applyAvatar(value));
  };

  return (
    <div className="flex w-full flex-col">
      <input
        ref={fileInputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp,image/gif"
        className="sr-only"
        onChange={(e) => {
          void onPickFile(e.target.files?.[0]);
          e.target.value = "";
        }}
      />

      <div className="flex items-center gap-10 py-6 pr-2">
        <div className="relative shrink-0">
          <button
            type="button"
            onClick={() => setPickerOpen(true)}
            aria-label={t("settings.profile.changePicture")}
            className={cn(
              "group relative grid overflow-hidden focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
              avatarShape === "rounded"
                ? "rounded-[22%]"
                : avatarShape === "none" && shownAvatar
                  ? "rounded-none"
                  : "rounded-full",
            )}
          >
            <UserAvatar
              name={previewName}
              imageUrl={shownAvatar}
              size="lg"
              className="size-[calc(128px*var(--ui-space-scale,1))] text-[calc(3.2rem*var(--ui-font-scale,1))]"
            />
            <span className="absolute inset-0 flex items-center justify-center rounded-[inherit] bg-black/45 opacity-0 any-pointer-coarse:opacity-100 transition-opacity group-hover:opacity-100">
              <HugeiconsIcon
                icon={ImageIcon}
                className="size-8 text-white"
                strokeWidth={2}
              />
            </span>
          </button>

          <Dialog open={pickerOpen} onOpenChange={setPickerOpen}>
            <DialogTrigger asChild={true}>
              <button
                type="button"
                aria-label={t("settings.profile.pictureOptions")}
                title={t("settings.profile.pictureOptions")}
                className="absolute top-[85.36%] left-[85.36%] flex size-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-border bg-background text-foreground shadow-[0_2px_8px_-2px_rgba(0,0,0,0.16)] transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.14*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.2*var(--contrast-wash-gain,1)))]"
              >
                <HugeiconsIcon
                  icon={Edit03Icon}
                  className="size-4.5"
                  strokeWidth={2}
                />
              </button>
            </DialogTrigger>
            <DialogContent
              className="max-h-[85vh] w-[calc(460px*var(--ui-space-scale,1))] max-w-[calc(100vw-2rem)] gap-0 overflow-y-auto overscroll-contain rounded-[28px] p-7 pt-10 [--scroll-radius:28px] [scrollbar-width:none]! [&::-webkit-scrollbar]:w-0! [&::-webkit-scrollbar]:hidden"
              data-profile-avatar-picker=""
              // Radix takes Escape in the capture phase, before the field sees it: while
              // renaming, Escape cancels the edit and keeps the sheet open.
              onEscapeKeyDown={(e) => {
                if (!editingName) return;
                e.preventDefault();
                // An IME's Escape dismisses its candidate list, not the rename.
                if (e.isComposing || e.keyCode === 229) return;
                cancelNameEdit();
              }}
            >
              <DialogTitle className="sr-only">
                {t("settings.profile.pictureOptions")}
              </DialogTitle>
              <div className="flex flex-col items-center">
                <UserAvatar
                  name={previewName}
                  imageUrl={shownAvatar}
                  size="lg"
                  className="size-24 text-[calc(2.4rem*var(--ui-font-scale,1))]"
                />
                {editingName ? (
                  <input
                    // biome-ignore lint/a11y/noAutofocus: the field opens because the user clicked the name.
                    autoFocus={true}
                    value={draftName}
                    placeholder={loginName || "Unsloth"}
                    maxLength={PROFILE_TEXT_MAX_LENGTH}
                    aria-label={t("settings.profile.displayName")}
                    onChange={(e) => setDraftName(e.target.value)}
                    {...nameIme}
                    onBlur={() => {
                      nameIme.onBlur();
                      if (nameEditCancelled.current) return;
                      saveName();
                      setEditingName(false);
                    }}
                    onKeyDown={(e) => {
                      // Enter that confirms an IME candidate stays in the field.
                      if (imeOwnsInputKeydown(e, nameImeRef.current)) return;
                      if (e.key === "Enter") e.currentTarget.blur();
                    }}
                    className="mt-4 w-full border-0 bg-transparent p-0 text-center font-heading text-ui-30 font-semibold tracking-[-0.02em] caret-foreground shadow-none outline-none ring-0 placeholder:text-muted-foreground focus:outline-none focus-visible:ring-0"
                  />
                ) : (
                  <button
                    type="button"
                    onClick={() => {
                      nameEditCancelled.current = false;
                      setEditingName(true);
                    }}
                    title={t("settings.profile.displayName")}
                    className="mt-4 max-w-full cursor-text truncate rounded-full px-3 font-heading text-ui-30 font-semibold tracking-[-0.02em] transition-colors hover:bg-nav-surface-hover"
                  >
                    {previewName}
                  </button>
                )}
                <AvatarShapeToggle
                  className="mt-4"
                  label={t("settings.profile.avatarShape")}
                  value={avatarShape}
                  onChange={setAvatarShape}
                  options={[
                    { value: "none", label: t("settings.profile.avatarShapeNone") },
                    { value: "circle", label: t("settings.profile.avatarShapeCircle") },
                    { value: "rounded", label: t("settings.profile.avatarShapeRounded") },
                  ]}
                />
              </div>
              <div className="mt-8 grid grid-cols-5 gap-2.5">
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  aria-label={t("settings.profile.uploadPhoto")}
                  title={t("settings.profile.uploadPhoto")}
                  className={cn(TILE, "text-muted-foreground")}
                >
                  <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.5} className="size-8" />
                </button>
                <button
                  type="button"
                  onClick={() => pickAvatarValue(null)}
                  aria-pressed={shownAvatar === null}
                  aria-label={t("settings.profile.removePhoto")}
                  title={t("settings.profile.removePhoto")}
                  className={cn(TILE, shownAvatar === null && SELECTED)}
                >
                  <UserAvatar
                    name={previewName}
                    imageUrl={null}
                    size="lg"
                    shape="circle"
                    className="size-[62%] text-[calc(1.25rem*var(--ui-font-scale,1))]"
                  />
                </button>
                {uploaded ? (
                  <button
                    type="button"
                    onClick={() => pickAvatarValue(uploaded)}
                    aria-pressed={true}
                    className={cn(TILE, SELECTED)}
                  >
                    <img src={uploaded} alt="" className="size-[78%] rounded-[18%] object-cover" />
                  </button>
                ) : null}
                {SLOTH_AVATARS.map((path) => {
                  const url = publicAssetUrl(path);
                  const selected = shownAvatar === url;
                  const label =
                    path
                      .split("/")
                      .pop()
                      ?.replace(PNG_SUFFIX, "")
                      .replace(SLOTH_NAME, "")
                      .trim() ?? "sloth";
                  return (
                    <button
                      key={path}
                      type="button"
                      onClick={() => pickAvatarValue(url)}
                      aria-pressed={selected}
                      aria-label={label}
                      title={label}
                      className={cn(TILE, selected && SELECTED)}
                    >
                      <img src={url} alt="" loading="lazy" className="size-[82%] object-contain" />
                    </button>
                  );
                })}
              </div>
            </DialogContent>
          </Dialog>
        </div>

        {/* Name fields sit beside the picture. These are not SettingsRows, so
            data-settings-label is set by hand for settings search. */}
        <div className="flex min-w-0 flex-1 flex-col gap-3">
          <div
            data-settings-label={t("settings.profile.displayName")}
            className="flex min-w-0 flex-col gap-1.5"
          >
            <Label
              htmlFor="profile-display-name"
              className="text-xs font-medium text-muted-foreground"
            >
              {t("settings.profile.displayName")}
            </Label>
            <Input
              id="profile-display-name"
              type="text"
              value={draftName}
              maxLength={PROFILE_TEXT_MAX_LENGTH}
              onChange={(e) => setDraftName(e.target.value)}
              onBlur={saveName}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  e.currentTarget.blur();
                }
              }}
              autoComplete="off"
              placeholder={loginName || "Unsloth"}
              className="h-9 w-full rounded-full text-sm"
            />
          </div>

          <div
            data-settings-label={t("settings.profile.nickname")}
            className="flex min-w-0 flex-col gap-1.5"
          >
            <Label
              htmlFor="profile-nickname"
              className="text-xs font-medium text-muted-foreground"
            >
              {t("settings.profile.nickname")}
            </Label>
            <Input
              id="profile-nickname"
              type="text"
              value={draftNickname}
              maxLength={PROFILE_TEXT_MAX_LENGTH}
              onChange={(e) => setDraftNickname(e.target.value)}
              onBlur={saveNickname}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  e.currentTarget.blur();
                }
              }}
              autoComplete="off"
              placeholder={t("settings.profile.nicknamePlaceholder")}
              className="h-9 w-full rounded-full text-sm"
            />
          </div>
        </div>
      </div>

      {imageError ? (
        <p className="pt-2 text-xs text-destructive" role="alert">
          {imageError}
        </p>
      ) : null}
    </div>
  );
}
