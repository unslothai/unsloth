// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ComponentType, ReactNode } from "react";
import { lazyWithoutSuspense } from "@/lib/lazy-without-suspense";
import { onceLoader } from "@/lib/once-loader";
import { useInClawThread } from "../claw-thread-context";

type ClawWindow = typeof import("./window");

const loader = onceLoader(() => import("./window"));

export const ClawStage = lazyWithoutSuspense(() => loader.load().then((window) => window.ClawStage));
export const ClawHeader = lazyWithoutSuspense(() => loader.load().then((window) => window.ClawHeader));

export function preloadClawWindow(): Promise<unknown> {
  return Promise.all([ClawStage.preload(), ClawHeader.preload()]);
}

/** ClawStage makes the thread context, so inside one the chunk is already here and these never wait. */
function inThread<P extends object>(pick: (window: ClawWindow) => ComponentType<P>): ComponentType<P> {
  return function ClawPart(props: P) {
    const inside = useInClawThread();
    const loaded = loader.current();
    if (!inside || !loaded) return (props as { children?: ReactNode }).children ?? null;
    const Part = pick(loaded);
    return <Part {...props} />;
  };
}

export const ClawComposerSlot = inThread((window) => window.ClawComposerSlot);
export const ClawComposerTop = inThread((window) => window.ClawComposerTop);
export const ClawComposerModel = inThread((window) => window.ClawComposerModel);
export const ClawChannelBadge = inThread((window) => window.ClawChannelBadge);
export const ClawDeliveryHeader = inThread((window) => window.ClawDeliveryHeader);
export const ClawMessageFiles = inThread((window) => window.ClawMessageFiles);
export const ClawSentFiles = inThread((window) => window.ClawSentFiles);
export const ClawUserBubble = inThread((window) => window.ClawUserBubble);
export const ClawAskBubble = inThread((window) => window.ClawAskBubble);
export const ClawBubble = inThread((window) => window.ClawBubble);
export const ClawBubbleActions = inThread((window) => window.ClawBubbleActions);
export const ClawJobNotice = inThread((window) => window.ClawJobNotice);
export const ClawMadeMedia = inThread((window) => window.ClawMadeMedia);
export const ClawMessageGap = inThread((window) => window.ClawMessageGap);
export const ClawReplyWork = inThread((window) => window.ClawReplyWork);
export const ClawTyping = inThread((window) => window.ClawTyping);
export const ClawMenuGroups = inThread((window) => window.ClawMenuGroups);
export const ClawMenuSettingsButton = inThread((window) => window.ClawMenuSettingsButton);
