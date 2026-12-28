// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { PlusItemText, PLUS_ITEM_DESCRIPTIONS, PlusSubContent } from "@/components/assistant-ui/plus-menu-parts";
import { Button } from "@/components/ui/button";
import {
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import {
  BUILT_IN_ENHANCE_OPTIONS,
  PromptEnhanceError,
  type PromptEnhanceOption,
  enhancePrompt,
  enhanceTyped,
  orderEnhanceOptions,
  usePromptEnhanceOptions,
  usePromptEnhanceRun,
} from "@/features/chat/prompt-enhance";
import { useChatPreferencesStore } from "@/features/chat/stores/chat-preferences-store";
import { useChatSplitStore } from "@/features/chat/stores/chat-split-store";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import {
  NEW_CHAT_DRAFT_ID,
  composerDraftKey,
  composerPasteDraftKey,
  isQueryDraftId,
  latestPasteDraft,
  publishDraft,
  temporaryDraftId,
  writeComposerDraft,
  writePasteDraft,
} from "@/features/chat/utils/composer-draft";
import {
  composerPastes,
  draftWithPastes,
  isTypedPart,
  splitInlinePastes,
} from "@/features/chat/utils/pasted-text";
import { NewChatNonceContext } from "@/features/chat/query-draft";
import { type TranslationKey, translate, useT } from "@/i18n";
import { ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import { toast } from "@/lib/toast";
import { useAui } from "@assistant-ui/react";
import {
  ArrowShrink02Icon,
  Delete02Icon,
  Edit03Icon,
  MagicWand01Icon,
  PinIcon,
  PinOffIcon,
  PlusSignIcon,
  QuillWrite02Icon,
  Refresh01Icon,
  SparklesIcon,
} from "@hugeicons/core-free-icons";
import { PinSolidIcon } from "@/lib/hugeicons-derived";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type KeyboardEvent,
  type RefObject,
  useContext,
  useRef,
  useState,
} from "react";
import { ListScrollbar } from "./composer-model-picker/list-scrollbar";

const ENHANCE_DRAFT_SOURCE = Symbol("prompt-enhance");

type Composer = {
  getState: () => { text: string; attachments: readonly { id: string }[] };
  setText: (text: string) => void;
  addAttachment: (file: File) => Promise<void>;
};

async function runEnhance(
  shown: Composer & {
    attachment: (selector: { id: string }) => { remove: () => Promise<void> };
  },
  own: Composer | null,
  saveDraft: ((text: string, pastes?: readonly string[]) => void) | null,
  mainThreadId: () => string | undefined,
  input: HTMLTextAreaElement | null,
  instruction: string,
  label: string,
  keepPastes = false,
  draftKey?: string,
) {
  const before = shown.getState().text;
  const pastes = composerPastes(shown.getState().attachments);
  const parts = splitInlinePastes(before);
  const typedOnly =
    keepPastes &&
    parts.some(isTypedPart) &&
    (pastes.length > 0 || parts.some((part) => part.pasted));
  const draft = draftWithPastes(before, pastes);
  if (!draft.trim() || usePromptEnhanceRun.getState().running) return;
  const threadAtStart = mainThreadId();
  const sameChat = () => mainThreadId() === threadAtStart;
  const target = (): Composer | null => own ?? (sameChat() ? shown : null);
  const controller = new AbortController();
  // setText lands late; keeping every streamed prefix would grow quadratically.
  const ours = [before];
  const remember = (text: string) => {
    ours.push(text);
    if (ours.length > 8) ours.splice(1, 1);
  };
  let settled = false;
  const write = (text: string) => {
    const composer = target();
    if (!composer) return;
    try {
      if (!ours.includes(composer.getState().text)) {
        settled = true;
        controller.abort();
        return;
      }
      remember(text);
      composer.setText(text);
    } catch {
      settled = true;
      controller.abort();
    }
  };
  const leaveChat = () => {
    if (settled) return;
    write(before);
    if (settled) return;
    // Reopening restores the saved draft, which may hold a partial rewrite.
    saveDraft?.(before);
    settled = true;
    controller.abort();
  };
  const stream = (text: string) => (sameChat() ? write(text) : leaveChat());
  const stopOnSwitch = useChatRuntimeStore.subscribe((state, prev) => {
    if (state.activeThreadId === prev.activeThreadId) return;
    const split = useChatSplitStore.getState().split;
    if (split && (state.activeThreadId === split.threadId || prev.activeThreadId === split.threadId) && sameChat()) return;
    leaveChat();
  });
  usePromptEnhanceRun.setState({ running: true, owner: threadAtStart, draftKey, leave: leaveChat });
  input?.setAttribute("data-enhancing", "");
  if (input) input.readOnly = true;
  const id = toast.loading(label, {
    cancel: { label: translate("common.cancel"), onClick: () => controller.abort() },
  });
  try {
    const after = typedOnly
      ? await enhanceTyped(parts, instruction, controller.signal, stream)
      : await enhancePrompt(
          draft,
          instruction,
          controller.signal,
          stream,
        );
    stream(after);
    const left = settled || typedOnly ? [] : shown.getState().attachments;
    const used = pastes.filter((paste) =>
      left.some((a) => a.id === paste.id),
    );
    for (const paste of used) void shown.attachment({ id: paste.id }).remove();
    toast.success(translate("chatExtras.promptEnhance.rewritten"), {
      id,
      duration: 8000,
      cancel: undefined,
      action: {
        label: translate("chatExtras.promptEnhance.undo"),
        onClick: () => {
          try {
            target()?.setText(before);
            for (const paste of used) void target()?.addAttachment(paste.file);
            if (!sameChat()) {
              saveDraft?.(before, used.map((paste) => paste.text));
            }
          } catch {
          }
        },
      },
    });
  } catch (error) {
    if (!settled) write(before);
    if (controller.signal.aborted) {
      toast.dismiss(id);
    } else {
      toast.error(translate("chatExtras.promptEnhance.rewriteFailed"), {
        id,
        cancel: undefined,
        description:
          error instanceof PromptEnhanceError || error instanceof Error
            ? error.message
            : undefined,
      });
    }
  } finally {
    stopOnSwitch();
    input?.removeAttribute("data-enhancing");
    if (input) input.readOnly = false;
    usePromptEnhanceRun.setState({ running: false, owner: undefined, draftKey: undefined, leave: undefined });
  }
}

// Radix menus take letters as typeahead and arrows as navigation.
function keepKeys(event: KeyboardEvent) {
  if (event.key !== "Escape") event.stopPropagation();
}

const ROW_ACTION =
  "relative flex size-[calc(20px*var(--ui-space-scale,1))] shrink-0 items-center justify-center text-muted-foreground opacity-0 transition-[opacity,color] hover:text-foreground focus-visible:opacity-100 group-hover/enhance:opacity-100 group-data-[highlighted]/enhance:opacity-100 max-md:opacity-100 before:pointer-events-none before:absolute before:inset-0 before:rounded-full before:transition-colors before:content-[''] hover:before:bg-[rgb(0_0_0_/_calc(0.05*var(--contrast-wash-gain,1)))] dark:hover:before:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] [&>svg]:relative";

type Draft = {
  id?: string;
  name: string;
  instruction: string;
  pinned?: boolean;
};

const BUILT_IN_LOOKS: Record<
  string,
  {
    verb: TranslationKey;
    name: TranslationKey;
    hint: TranslationKey;
    icon: typeof SparklesIcon;
  }
> = {
  improve: {
    verb: "chatExtras.promptEnhance.builtIn.improving",
    name: "chatExtras.promptEnhance.builtIn.improve",
    hint: "chatExtras.promptEnhance.builtIn.improveHint",
    icon: SparklesIcon,
  },
  rephrase: {
    verb: "chatExtras.promptEnhance.builtIn.rephrasing",
    name: "chatExtras.promptEnhance.builtIn.rephrase",
    hint: "chatExtras.promptEnhance.builtIn.rephraseHint",
    icon: Refresh01Icon,
  },
  shorten: {
    verb: "chatExtras.promptEnhance.builtIn.shortening",
    name: "chatExtras.promptEnhance.builtIn.shorten",
    hint: "chatExtras.promptEnhance.builtIn.shortenHint",
    icon: ArrowShrink02Icon,
  },
};

export function PromptEnhanceSubmenu({
  inputRef,
  disabled,
  disabledHint,
  onClose,
}: {
  inputRef: RefObject<HTMLTextAreaElement | null>;
  disabled: boolean;
  disabledHint?: string;
  onClose: () => void;
}) {
  const t = useT();
  const aui = useAui();
  const newChatNonce = useContext(NewChatNonceContext);
  const running = usePromptEnhanceRun((s) => s.running);
  const custom = usePromptEnhanceOptions((s) => s.custom);
  const save = usePromptEnhanceOptions((s) => s.save);
  const remove = usePromptEnhanceOptions((s) => s.remove);
  const togglePin = usePromptEnhanceOptions((s) => s.togglePin);
  const restore = usePromptEnhanceOptions((s) => s.restore);
  const deleteOption = (o: PromptEnhanceOption) => {
    const index = usePromptEnhanceOptions
      .getState()
      .custom.findIndex((c) => c.id === o.id);
    remove(o.id);
    toast(t("chatExtras.promptEnhance.deleted", { name: o.name }), {
      action: {
        label: t("chatExtras.promptEnhance.undo"),
        onClick: () => restore(o, index),
      },
    });
  };
  const [describe, setDescribe] = useState("");
  const [draft, setDraft] = useState<Draft | null>(null);
  const [expanded, setExpanded] = useState(false);
  const describeRef = useRef<HTMLTextAreaElement | null>(null);
  const instructionRef = useRef<HTMLTextAreaElement | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);

  const run = (instruction: string, label: string, keepPastes = false) => {
    setDescribe("");
    const threadId = aui.threads().getState().mainThreadId;
    let own: Composer | null = null;
    try {
      own =
        aui
          .threads()
          .__internal_getAssistantRuntime?.()
          ?.threads.getById(threadId).composer ?? null;
    } catch {
      own = null;
    }
    const item = aui.threadListItem().getState();
    const queryId =
      !item.remoteId && isQueryDraftId(newChatNonce) ? newChatNonce : null;
    const shared =
      useChatPreferencesStore.getState().shareComposerDraft && !queryId;
    const draftId = item.remoteId ?? queryId ?? NEW_CHAT_DRAFT_ID;
    const draftKey = composerDraftKey(draftId, shared);
    const pasteDraftKey = composerPasteDraftKey(draftId, shared);
    const saveDraft = useChatRuntimeStore.getState().incognito
      ? null
      : (text: string, pastes: readonly string[] = []) => {
          if (!item.remoteId && temporaryDraftId(newChatNonce)) return;
          writeComposerDraft(draftKey, text);
          if (shared) publishDraft(text, ENHANCE_DRAFT_SOURCE);
          if (pastes.length > 0) {
            writePasteDraft(pasteDraftKey, [
              ...latestPasteDraft(pasteDraftKey),
              ...pastes,
            ]);
          }
        };
    void runEnhance(
      aui.composer(),
      own,
      saveDraft,
      () => aui.threads().getState().mainThreadId,
      inputRef.current,
      instruction,
      label,
      keepPastes,
      saveDraft ? draftKey : undefined,
    );
  };
  const runDescribed = () => {
    const instruction = describe.trim();
    if (!instruction) return;
    onClose();
    run(instruction, t("chatExtras.promptEnhance.rewriting"));
  };

  const rowText = (o: PromptEnhanceOption) => (
    <span className="flex min-w-0 flex-1 flex-col">
      <span className="truncate">{o.name}</span>
      <span className="truncate text-ui-12 text-muted-foreground">
        {o.hint}
      </span>
    </span>
  );

  const builtIn = (o: PromptEnhanceOption) => {
    const look = BUILT_IN_LOOKS[o.id];
    return (
      <DropdownMenuItem
        key={o.id}
        onSelect={() =>
          run(o.instruction, t(look?.verb ?? "chatExtras.promptEnhance.enhancing"), true)
        }
      >
        <HugeiconsIcon icon={look?.icon ?? SparklesIcon} strokeWidth={2} />
        {rowText(
          look ? { ...o, name: t(look.name), hint: t(look.hint) } : o,
        )}
      </DropdownMenuItem>
    );
  };

  const yours = (o: PromptEnhanceOption) => {
    const actions = [
      {
        id: "edit",
        label: t("chatExtras.promptEnhance.edit"),
        labelFor: t("chatExtras.promptEnhance.editOption", { name: o.name }),
        icon: Edit03Icon,
        onClick: () =>
          setDraft({
            id: o.id,
            name: o.name,
            instruction: o.instruction,
            pinned: o.pinned,
          }),
      },
      {
        id: "delete",
        label: t("common.delete"),
        labelFor: t("chatExtras.promptEnhance.deleteOption", { name: o.name }),
        icon: Delete02Icon,
        onClick: () => deleteOption(o),
      },
      {
        id: "pin",
        label: t(o.pinned ? "chatExtras.promptEnhance.unpin" : "chatExtras.promptEnhance.pin"),
        labelFor: t(
          o.pinned
            ? "chatExtras.promptEnhance.unpinOption"
            : "chatExtras.promptEnhance.pinOption",
          { name: o.name },
        ),
        icon: o.pinned ? PinOffIcon : PinIcon,
        onClick: () => togglePin(o.id),
      },
    ];
    return (
      <DropdownMenuItem
        key={o.id}
        className="group/enhance"
        onSelect={() =>
          run(o.instruction, t("chatExtras.promptEnhance.running", { name: o.name }))
        }
      >
        <HugeiconsIcon icon={QuillWrite02Icon} strokeWidth={2} />
        {rowText(o)}
        <span className="relative flex shrink-0 items-center gap-1">
          {o.pinned ? (
            <HugeiconsIcon
              icon={PinSolidIcon}
              strokeWidth={1.75}
              className="absolute right-0 size-[calc(14px*var(--ui-space-scale,1))] text-muted-foreground transition-opacity group-hover/enhance:opacity-0 group-data-[highlighted]/enhance:opacity-0"
            />
          ) : null}
          {actions.map((action) => (
            <button
              key={action.id}
              type="button"
              aria-label={action.labelFor}
              title={action.label}
              className={ROW_ACTION}
              // Radix selects the row on a pointerup without a pointerdown.
              onPointerDown={(event) => event.stopPropagation()}
              onPointerUp={(event) => event.stopPropagation()}
              onClick={(event) => {
                event.preventDefault();
                event.stopPropagation();
                action.onClick();
              }}
            >
              <HugeiconsIcon
                icon={action.icon}
                strokeWidth={1.75}
                className="size-[calc(14px*var(--ui-space-scale,1))]"
              />
            </button>
          ))}
        </span>
      </DropdownMenuItem>
    );
  };

  const canSave = Boolean(draft?.instruction.trim());
  const saveDraft = () => {
    if (!(draft && canSave)) return;
    save(draft);
    if (draft.id) {
      const now = usePromptEnhanceOptions
        .getState()
        .custom.find((o) => o.id === draft.id);
      if (now && Boolean(now.pinned) !== Boolean(draft.pinned)) {
        togglePin(draft.id);
      }
    }
    setDraft(null);
  };

  const trigger = (
    <DropdownMenuSubTrigger disabled={disabled || running}>
      <HugeiconsIcon icon={MagicWand01Icon} strokeWidth={2} />
      <PlusItemText label={t("settings.chat.menu.enhancePrompt")} description={PLUS_ITEM_DESCRIPTIONS.enhancePrompt} />
    </DropdownMenuSubTrigger>
  );

  return (
    <DropdownMenuSub
      onOpenChange={(open) => {
        if (!open) {
          setDraft(null);
          setExpanded(false);
        }
      }}
    >
      {disabled && disabledHint ? (
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <div>{trigger}</div>
          </TooltipTrigger>
          <TooltipContent side="right" sideOffset={8} className="max-w-64">
            {disabledHint}
          </TooltipContent>
        </Tooltip>
      ) : (
        trigger
      )}
      <PlusSubContent
        collisionPadding={16}
        className="unsloth-plus-menu plus-sub-rect w-[calc(296px*var(--ui-space-scale,1))]"
      >
        {draft ? (
          <div className="flex flex-col gap-2 p-1" onKeyDown={keepKeys}>
            <DropdownMenuItem
              onSelect={(event) => {
                event.preventDefault();
                setDraft(null);
              }}
            >
              <HugeiconsIcon icon={ChevronLeftStandardIcon} strokeWidth={2} />
              {t(
                draft.id
                  ? "chatExtras.promptEnhance.editTitle"
                  : "chatExtras.promptEnhance.newTitle",
              )}
            </DropdownMenuItem>
            <Input
              autoFocus={true}
              placeholder={t("chatExtras.promptEnhance.namePlaceholder")}
              value={draft.name}
              onChange={(e) => setDraft({ ...draft, name: e.target.value })}
            />
            <div className="relative">
              <Textarea
                ref={instructionRef}
                placeholder={t("chatExtras.promptEnhance.instructionPlaceholder")}
                value={draft.instruction}
                onChange={(e) =>
                  setDraft({ ...draft, instruction: e.target.value })
                }
                className="prompt-enhance-scroll min-h-20 max-h-[calc(160px*var(--ui-space-scale,1))] overflow-y-auto"
              />
              <ListScrollbar
                target={
                  instructionRef as unknown as RefObject<HTMLDivElement | null>
                }
              />
            </div>
            <div className="flex items-center gap-1">
              {draft.id ? (
                <>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() =>
                      setDraft({ ...draft, pinned: !draft.pinned })
                    }
                  >
                    <HugeiconsIcon
                      icon={draft.pinned ? PinOffIcon : PinIcon}
                      strokeWidth={2}
                    />
                    {t(
                      draft.pinned
                        ? "chatExtras.promptEnhance.unpin"
                        : "chatExtras.promptEnhance.pin",
                    )}
                  </Button>
                  <Button
                    variant="ghost"
                    size="sm"
                    className="text-destructive hover:text-destructive"
                    onClick={() => {
                      const target = custom.find((o) => o.id === draft.id);
                      if (target) deleteOption(target);
                      setDraft(null);
                    }}
                  >
                    <HugeiconsIcon icon={Delete02Icon} strokeWidth={2} />
                    {t("common.delete")}
                  </Button>
                </>
              ) : null}
              <Button
                variant="dark"
                size="sm"
                className="ml-auto"
                disabled={!canSave}
                onClick={saveDraft}
              >
                {t("common.save")}
              </Button>
            </div>
          </div>
        ) : (
          <>
            <div className="relative px-1 pt-0.5 pb-1" onKeyDown={keepKeys}>
              {expanded ? (
                <>
                  <Textarea
                    ref={describeRef}
                    autoFocus={true}
                    placeholder={t("chatExtras.promptEnhance.describePlaceholder")}
                    value={describe}
                    onChange={(e) => setDescribe(e.target.value)}
                    onKeyDown={(e) => {
                      if (
                        e.key === "Enter" &&
                        (e.metaKey || e.ctrlKey) &&
                        !e.nativeEvent.isComposing
                      ) {
                        e.preventDefault();
                        runDescribed();
                      }
                    }}
                    className="prompt-enhance-scroll min-h-28 max-h-[calc(200px*var(--ui-space-scale,1))] overflow-y-auto pr-9"
                  />
                  <ListScrollbar
                    target={
                      describeRef as unknown as RefObject<HTMLDivElement | null>
                    }
                  />
                  <div className="mt-2 flex justify-end">
                    <Button
                      variant="dark"
                      size="sm"
                      disabled={!describe.trim()}
                      onClick={runDescribed}
                    >
                      {t("chatExtras.promptEnhance.rewrite")}
                    </Button>
                  </div>
                </>
              ) : (
                <Input
                  placeholder={t("chatExtras.promptEnhance.describePlaceholder")}
                  value={describe}
                  onChange={(e) => setDescribe(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.nativeEvent.isComposing) {
                      e.preventDefault();
                      runDescribed();
                    }
                  }}
                  className="pr-9"
                />
              )}
              <button
                type="button"
                aria-label={t(
                  expanded
                    ? "chatExtras.promptEnhance.collapse"
                    : "chatExtras.promptEnhance.expand",
                )}
                aria-expanded={expanded}
                className="absolute top-0.5 right-1 flex size-9 items-center justify-center rounded-full text-muted-foreground transition-colors hover:text-foreground"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => setExpanded((v) => !v)}
              >
                <svg
                  viewBox="0 0 20 20"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth={2.25}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  className="size-3.5"
                  aria-hidden={true}
                >
                  <path
                    d={expanded ? "M13 2v5h5M2 13h5v5" : "M11 4h5v5M4 11v5h5"}
                  />
                </svg>
              </button>
            </div>
            {BUILT_IN_ENHANCE_OPTIONS.map(builtIn)}
            {custom.length > 0 ? (
              <>
                <div className="relative">
                  <div
                    ref={listRef}
                    className="prompt-enhance-scroll max-h-[calc(200px*var(--ui-space-scale,1))] overflow-y-auto overscroll-contain"
                  >
                    {orderEnhanceOptions(custom).map(yours)}
                  </div>
                  <ListScrollbar target={listRef} flush={true} />
                </div>
              </>
            ) : null}
            <DropdownMenuSeparator />
            <DropdownMenuItem
              onSelect={(event) => {
                event.preventDefault();
                setDraft({ name: "", instruction: "" });
              }}
            >
              <HugeiconsIcon icon={PlusSignIcon} strokeWidth={2} />
              {t("chatExtras.promptEnhance.addYourOwn")}
            </DropdownMenuItem>
          </>
        )}
      </PlusSubContent>
    </DropdownMenuSub>
  );
}
