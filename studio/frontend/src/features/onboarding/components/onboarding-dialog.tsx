// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { armPlusMenuHint } from "@/components/assistant-ui/plus-menu-hint";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { triggerShortcut } from "@/features/settings/hooks/use-shortcut";
import { LlamaCppImportDialog } from "@/features/settings/components/llamacpp-import-dialog";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { TOUR_OPEN_EVENT, isTourListening } from "@/features/tour";
import { useT } from "@/i18n";
import {
  ChevronLeftStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { AnimatePresence, LayoutGroup, motion } from "motion/react";
import { useCallback, useEffect, useRef, useState } from "react";
import { saveOnboarding } from "../api";
import {
  CHAT_TOUR,
  ONBOARDING_PAGES,
  OUTSIDE_DISMISS_WINDOW_MS,
  type OnboardingPageId,
  outsideClickCloses,
  stepIndex,
} from "../lib/pages";
import { useOnboardingStore } from "../store";
import { useChatImport } from "../use-chat-import";
import { useDeviceSummary } from "../use-device-summary";
import { LookStep } from "./look-steps";
import { DoneStep, WelcomeStep } from "./onboarding-steps";

const EASE_OUT_EXPO = [0.16, 1, 0.3, 1] as const;

function whenReady(attempt: () => boolean, timeoutMs = 3000): void {
  const deadline = Date.now() + timeoutMs;
  const tick = () => {
    if (attempt() || Date.now() > deadline) return;
    window.setTimeout(tick, 120);
  };
  window.setTimeout(tick, 120);
}

function ProgressDots({
  pages,
  page,
  onPick,
}: {
  pages: OnboardingPageId[];
  page: OnboardingPageId;
  onPick: (index: number) => void;
}) {
  const t = useT();
  const current = pages.indexOf(page);
  return (
    <div className="pointer-events-none absolute inset-x-0 flex justify-center">
      {pages.map((p, i) => (
        <button
          key={p}
          type="button"
          aria-label={t("onboarding.progress", {
            current: i + 1,
            total: pages.length,
          })}
          aria-current={i === current ? "step" : undefined}
          onClick={() => onPick(i)}
          className="group pointer-events-auto flex h-6 items-center rounded-full px-[3px] outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <span
            className={cn(
              "block h-1.5 rounded-full transition-all duration-300",
              i === current
                ? "bg-control-accent w-5"
                : i < current
                  ? "bg-muted-foreground group-hover:bg-foreground w-1.5"
                  : "bg-muted-foreground/30 group-hover:bg-muted-foreground w-1.5",
            )}
          />
        </button>
      ))}
    </div>
  );
}

const NUDGE: Keyframe[] = [
  { transform: "translateX(0)" },
  { transform: "translateX(-6px)" },
  { transform: "translateX(5px)" },
  { transform: "translateX(-3px)" },
  { transform: "translateX(0)" },
];

const PILL =
  "h-11 rounded-full text-sm font-semibold [font-family:var(--font-heading)] tracking-[0.01em]";

export function OnboardingDialog({ pages }: { pages: OnboardingPageId[] }) {
  const t = useT();
  const navigate = useNavigate();
  const close = useOnboardingStore((s) => s.close);
  const device = useDeviceSummary();
  const [index, setIndex] = useState(0);
  const [direction, setDirection] = useState(1);
  const seen = useRef(new Set<OnboardingPageId>());
  const cardRef = useRef<HTMLDivElement>(null);
  const primaryRef = useRef<HTMLButtonElement>(null);
  const page = pages[index];
  const last = index === pages.length - 1;

  const record = useCallback((id: OnboardingPageId, completed = false) => {
    seen.current.add(id);
    void saveOnboarding([...seen.current], completed).catch(() => {});
  }, []);

  // Recorded first: imported chats look like an existing user's, whose setup is skipped on a reload.
  const chatImport = useChatImport(() => record("welcome"));

  const skipAll = useCallback(() => {
    void saveOnboarding([...ONBOARDING_PAGES], true).catch(() => {});
    armPlusMenuHint();
    close();
  }, [close]);

  const finish = useCallback((next: "chat" | "model" | "image" | "tour" = "chat") => {
    for (const p of pages) seen.current.add(p);
    record(page, true);
    close();
    if (next === "image") {
      void navigate({ to: "/images" });
      return;
    }
    void navigate({ to: "/chat" });
    if (next === "tour") {
      whenReady(() => {
        if (!isTourListening(CHAT_TOUR)) return false;
        window.dispatchEvent(
          new CustomEvent(TOUR_OPEN_EVENT, { detail: { id: CHAT_TOUR } }),
        );
        return true;
      });
    } else {
      armPlusMenuHint();
      whenReady(() => triggerShortcut("openModelPicker"));
    }
  }, [close, navigate, page, pages, record]);

  // The exiting step stays clickable: one move per swap, or a double click skips a step.
  const swapping = useRef(false);
  const move = useCallback(
    (target: number) => {
      const to = stepIndex(target, pages.length);
      if (swapping.current || to === index) return;
      swapping.current = true;
      if (to > index) record(page);
      setDirection(to > index ? 1 : -1);
      setIndex(to);
    },
    [index, page, pages.length, record],
  );

  const next = useCallback(() => {
    if (swapping.current) return;
    if (last) {
      finish();
      return;
    }
    move(index + 1);
  }, [finish, index, last, move]);

  const goTo = move;
  const back = useCallback(() => move(index - 1), [index, move]);

  // A step swap unmounts whatever held focus; left on the body, keystrokes reach the composer behind.
  const keepFocusInside = useCallback(() => {
    swapping.current = false;
    if (!cardRef.current?.contains(document.activeElement)) {
      primaryRef.current?.focus();
    }
  }, []);

  const renderStep = (id: OnboardingPageId) =>
    id === "welcome" ? (
      <WelcomeStep onSubmit={next} chatImport={chatImport} />
    ) : id === "look" ? (
      <LookStep />
    ) : (
      <DoneStep
        device={device}
        onTour={() => finish("tour")}
        onPickModel={() => finish("model")}
        onCreateImage={() => finish("image")}
      />
    );

  const primaryLabel =
    page === "welcome"
      ? t("onboarding.getStarted")
      : last
        ? t("onboarding.done.open")
        : t("onboarding.continue");

  const current = pages.indexOf(page);

  const armedAt = useRef<number | null>(null);
  const disarmTimer = useRef<number | undefined>(undefined);
  const disarm = useCallback(() => {
    if (armedAt.current === null) return;
    armedAt.current = null;
    window.clearTimeout(disarmTimer.current);
  }, []);
  useEffect(() => () => window.clearTimeout(disarmTimer.current), []);

  const armOutsideDismiss = useCallback(() => {
    armedAt.current = Date.now();
    window.clearTimeout(disarmTimer.current);
    disarmTimer.current = window.setTimeout(disarm, OUTSIDE_DISMISS_WINDOW_MS);
    if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      cardRef.current?.animate(NUDGE, { duration: 320, easing: "ease-out" });
    }
  }, [disarm]);

  return (
    <Dialog open={true} onOpenChange={(open) => !open && skipAll()}>
      <DialogContent
        ref={cardRef}
        data-onboarding=""
        showCloseButton={false}
        onPointerDownCapture={disarm}
        onPointerDownOutside={(e) => {
          if (useSettingsDialogStore.getState().open) return;
          if (outsideClickCloses(armedAt.current, Date.now())) return;
          e.preventDefault();
          armOutsideDismiss();
        }}
        onInteractOutside={(e) => {
          if (useSettingsDialogStore.getState().open) e.preventDefault();
        }}
        onEscapeKeyDown={(e) => {
          if (useSettingsDialogStore.getState().open) e.preventDefault();
        }}
        onOpenAutoFocus={(e) => {
          e.preventDefault();
          primaryRef.current?.focus();
        }}
        className="flex max-h-[calc(100dvh-var(--studio-window-chrome-top,0px)-2rem)] min-h-[min(calc(41.5rem*var(--ui-space-scale,1)),calc(100dvh-var(--studio-window-chrome-top,0px)-2rem))] flex-col gap-0 overflow-hidden not-dark:bg-white p-0 sm:max-w-[calc(45rem*var(--ui-space-scale,1))] sm:rounded-[2rem]"
      >
        <LlamaCppImportDialog
          open={chatImport.guideOpen}
          onOpenChange={chatImport.setGuideOpen}
          onChooseFile={chatImport.chooseFile}
        />
        <DialogTitle className="sr-only">
          {t("onboarding.dialogTitle")}
        </DialogTitle>
        <DialogDescription className="sr-only">
          {t("onboarding.progress", {
            current: current + 1,
            total: pages.length,
          })}
        </DialogDescription>
        <div className="absolute top-4 right-4 z-10">
          <DialogClose asChild={true}>
            <Button
              variant="ghost"
              size="icon-sm"
              className="text-muted-foreground rounded-full"
              aria-label={t("onboarding.close")}
            >
              <HugeiconsIcon
                icon={Cancel01Icon}
                className="size-4"
                strokeWidth={2}
              />
            </Button>
          </DialogClose>
        </div>
        <div className="relative flex min-h-0 flex-1 flex-col overflow-x-hidden overflow-y-auto px-6 py-12 [mask-image:linear-gradient(to_bottom,transparent,black_calc(2.5rem*var(--ui-space-scale,1)),black_calc(100%-2.5rem*var(--ui-space-scale,1)),transparent)] sm:px-14">
          {/* One grid cell for every step: the card keeps the tallest step's height. */}
          <div className="mx-auto my-auto grid w-full grid-cols-1 max-w-[calc(33rem*var(--ui-space-scale,1))]">
          <AnimatePresence
            mode="wait"
            initial={false}
            custom={direction}
            onExitComplete={keepFocusInside}
          >
            <motion.div
              key={page}
              className="col-start-1 row-start-1 flex flex-col justify-center"
              custom={direction}
              variants={{
                enter: (d: number) => ({
                  opacity: 0,
                  y: 14 * d,
                  filter: "blur(8px)",
                }),
                center: { opacity: 1, y: 0, filter: "blur(0px)" },
                exit: (d: number) => ({
                  opacity: 0,
                  y: -8 * d,
                  filter: "blur(4px)",
                  transition: { duration: 0.16, ease: "easeIn" },
                }),
              }}
              initial="enter"
              animate="center"
              exit="exit"
              transition={{
                duration: 0.42,
                ease: EASE_OUT_EXPO,
                opacity: { duration: 0.3 },
              }}
            >
              {renderStep(page)}
            </motion.div>
          </AnimatePresence>
          {/* After the live step, so its ids win getElementById; inert keeps autofocus and readers off.
              Own LayoutGroup id: a copy sharing the live step's layoutIds would take over its animations. */}
          <LayoutGroup id="onboarding-sizer">
            {pages.map((id) => (
              <div
                key={id}
                aria-hidden={true}
                inert={true}
                className="pointer-events-none invisible col-start-1 row-start-1 flex flex-col"
              >
                {renderStep(id)}
              </div>
            ))}
          </LayoutGroup>
          </div>
        </div>
        <div className="relative flex shrink-0 items-center justify-between gap-3 px-6 pt-1 pb-6 sm:px-8 sm:pb-6">
          <ProgressDots pages={pages} page={page} onPick={goTo} />
          {page === "welcome" ? (
            <button
              type="button"
              className="text-muted-foreground hover:text-foreground px-2 text-sm font-medium transition-colors"
              onClick={skipAll}
            >
              {t("onboarding.skipSetup")}
            </button>
          ) : index > 0 ? (
            <Button
              variant="muted"
              size="icon-lg"
              className="size-11 rounded-full"
              aria-label={t("onboarding.back")}
              onClick={back}
            >
              <HugeiconsIcon
                icon={ChevronLeftStandardIcon}
                className="size-4.5"
                strokeWidth={2}
              />
            </Button>
          ) : (
            <span />
          )}
          <Button
            ref={primaryRef}
            variant="primary"
            className={cn(
              PILL,
              "bg-control-accent text-control-accent-foreground hover:bg-control-accent/85 min-w-36 gap-2 pr-5 pl-6 max-sm:min-w-0 max-sm:pr-4 max-sm:pl-5",
            )}
            onClick={next}
          >
            {primaryLabel}
            <HugeiconsIcon
              icon={ChevronRightStandardIcon}
              className="size-4"
              strokeWidth={2}
            />
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
