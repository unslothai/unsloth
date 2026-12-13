// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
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
  orderEnhanceOptions,
  usePromptEnhanceOptions,
  usePromptEnhanceRun,
} from "@/features/chat/prompt-enhance";
import { useChatPreferencesStore } from "@/features/chat/stores/chat-preferences-store";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import {
  NEW_CHAT_DRAFT_ID,
  composerDraftKey,
  composerPasteDraftKey,
  isQueryDraftId,
  latestPasteDraft,
  publishDraft,
  writeComposerDraft,
  writePasteDraft,
} from "@/features/chat/utils/composer-draft";
import {
  composerPastes,
  draftWithPastes,
} from "@/features/chat/utils/pasted-text";
import { NewChatNonceContext } from "@/features/chat/query-draft";
import { toast } from "@/lib/toast";
import { useAui } from "@assistant-ui/react";
import {
  ArrowLeft01Icon,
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
) {
  const before = shown.getState().text;
  const pastes = composerPastes(shown.getState().attachments);
  const draft = draftWithPastes(before, pastes);
  if (!draft.trim() || usePromptEnhanceRun.getState().running) return;
  const threadAtStart = mainThreadId();
  const sameChat = () => mainThreadId() === threadAtStart;
  // `own` stays on the starting chat; `shown` follows the open one.
  const target = (): Composer | null => own ?? (sameChat() ? shown : null);
  const controller = new AbortController();
  // Composer state can trail setText by a few writes; keeping every streamed prefix grows quadratically.
  const ours = [before];
  const remember = (text: string) => {
    ours.push(text);
    if (ours.length > 8) ours.splice(1, 1);
  };
  let settled = false;
  // Another writer won: stop and keep its text.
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
    if (state.activeThreadId !== prev.activeThreadId) leaveChat();
  });
  usePromptEnhanceRun.setState({ running: true });
  input?.setAttribute("data-enhancing", "");
  if (input) input.readOnly = true;
  const id = toast.loading(`${label}...`, {
    cancel: { label: "Cancel", onClick: () => controller.abort() },
  });
  try {
    const after = await enhancePrompt(
      draft,
      instruction,
      controller.signal,
      stream,
    );
    stream(after);
    const left = settled ? [] : shown.getState().attachments;
    const used = pastes.filter((paste) =>
      left.some((a) => a.id === paste.id),
    );
    for (const paste of used) void shown.attachment({ id: paste.id }).remove();
    toast.success("Prompt rewritten", {
      id,
      duration: 8000,
      cancel: undefined,
      action: {
        label: "Undo",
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
      toast.error("Couldn't rewrite the prompt", {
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
    usePromptEnhanceRun.setState({ running: false });
  }
}

// Radix menus treat letters as typeahead and arrows as navigation; text fields need them.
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

const BUILT_IN_LOOKS: Record<string, { verb: string; icon: typeof SparklesIcon }> = {
  improve: { verb: "Improving", icon: SparklesIcon },
  rephrase: { verb: "Rephrasing", icon: Refresh01Icon },
  shorten: { verb: "Shortening", icon: ArrowShrink02Icon },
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
  /** Closes the + menu: Enter in a field is not a menu selection. */
  onClose: () => void;
}) {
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
    toast(`Deleted "${o.name}"`, {
      action: { label: "Undo", onClick: () => restore(o, index) },
    });
  };
  const [describe, setDescribe] = useState("");
  const [draft, setDraft] = useState<Draft | null>(null);
  const [expanded, setExpanded] = useState(false);
  const describeRef = useRef<HTMLTextAreaElement | null>(null);
  const instructionRef = useRef<HTMLTextAreaElement | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);

  const run = (instruction: string, label: string) => {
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
    // Same slot as thread.tsx's draftKey.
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
    );
  };
  const runDescribed = () => {
    const instruction = describe.trim();
    if (!instruction) return;
    onClose();
    run(instruction, "Rewriting");
  };

  const rowText = (o: PromptEnhanceOption) => (
    <span className="flex min-w-0 flex-1 flex-col">
      <span className="truncate">{o.name}</span>
      <span className="truncate text-ui-12 text-muted-foreground">
        {o.hint}
      </span>
    </span>
  );

  const builtIn = (o: PromptEnhanceOption) => (
    <DropdownMenuItem
      key={o.id}
      onSelect={() => run(o.instruction, BUILT_IN_LOOKS[o.id]?.verb ?? "Enhancing")}
    >
      <HugeiconsIcon
        icon={BUILT_IN_LOOKS[o.id]?.icon ?? SparklesIcon}
        strokeWidth={2}
      />
      {rowText(o)}
    </DropdownMenuItem>
  );

  const yours = (o: PromptEnhanceOption) => {
    const actions = [
      {
        label: "Edit",
        icon: Edit03Icon,
        onClick: () =>
          setDraft({
            id: o.id,
            name: o.name,
            instruction: o.instruction,
            pinned: o.pinned,
          }),
      },
      { label: "Delete", icon: Delete02Icon, onClick: () => deleteOption(o) },
      {
        label: o.pinned ? "Unpin" : "Pin",
        icon: o.pinned ? PinOffIcon : PinIcon,
        onClick: () => togglePin(o.id),
      },
    ];
    return (
      <DropdownMenuItem
        key={o.id}
        className="group/enhance"
        onSelect={() => run(o.instruction, o.name)}
      >
        <HugeiconsIcon icon={QuillWrite02Icon} strokeWidth={2} />
        {rowText(o)}
        <span className="relative flex shrink-0 items-center gap-1">
          {o.pinned ? (
            <HugeiconsIcon
              icon={PinIcon}
              strokeWidth={1.75}
              className="absolute right-0 size-[calc(14px*var(--ui-space-scale,1))] text-muted-foreground transition-opacity group-hover/enhance:opacity-0 group-data-[highlighted]/enhance:opacity-0"
            />
          ) : null}
          {actions.map((action) => (
            <button
              key={action.label}
              type="button"
              aria-label={`${action.label} ${o.name}`}
              title={action.label}
              className={ROW_ACTION}
              // Radix selects the row on pointerup when it saw no pointerdown, so stop both.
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
      Enhance prompt
      <span className="ml-auto shrink-0 rounded-full bg-control-accent/10 px-2 py-1 text-ui-10 leading-none font-semibold text-control-accent">
        New
      </span>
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
          {/* A disabled row takes no pointer events. */}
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
      <DropdownMenuSubContent
        collisionPadding={16}
        className="unsloth-plus-menu w-[calc(296px*var(--ui-space-scale,1))]"
      >
        {draft ? (
          <div className="flex flex-col gap-2 p-1" onKeyDown={keepKeys}>
            <DropdownMenuItem
              onSelect={(event) => {
                event.preventDefault();
                setDraft(null);
              }}
            >
              <HugeiconsIcon icon={ArrowLeft01Icon} strokeWidth={2} />
              {draft.id ? "Edit option" : "New option"}
            </DropdownMenuItem>
            <Input
              autoFocus={true}
              placeholder="Name (optional)"
              value={draft.name}
              onChange={(e) => setDraft({ ...draft, name: e.target.value })}
            />
            <div className="relative">
              <Textarea
                ref={instructionRef}
                placeholder={
                  'What to do with the text, e.g. "Translate into English, politely"'
                }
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
                    {draft.pinned ? "Unpin" : "Pin"}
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
                    Delete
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
                Save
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
                    placeholder="Describe your change..."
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
                      Rewrite
                    </Button>
                  </div>
                </>
              ) : (
                <Input
                  placeholder="Describe your change..."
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
                aria-label={expanded ? "Collapse" : "Expand"}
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
              Add your own
            </DropdownMenuItem>
          </>
        )}
      </DropdownMenuSubContent>
    </DropdownMenuSub>
  );
}
