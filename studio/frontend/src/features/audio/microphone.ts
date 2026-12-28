// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


let stream: MediaStream | null = null;

export function microphoneOpened(opened: MediaStream): void {
  stream = opened;
}

export const microphoneOpen = (): boolean =>
  stream?.getAudioTracks().some(({ readyState }) => readyState === "live") ??
  false;
