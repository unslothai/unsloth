// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { type Pin, type Point, SHAPES, type ShapeId, type Stroke } from "./edit-geometry";

export type EditMode = "markup" | "comment" | "erase" | "resize";

interface Annotations {
  marks: Stroke[];
  pins: Pin[];
  revision: symbol | null;
}

export type ViewerAnnotations = Map<string, Annotations>;

interface Marks extends Annotations {
  mode: EditMode | null;
  erased: Stroke[];
  openPin: number | null;
  shape: ShapeId;
  extend: boolean;
  center: Point;
  shrink: number;
  peek: boolean;
}

interface EditSession extends Marks {
  color: string;
  thickness: number;
  set: (patch: Partial<Omit<EditSession, "set" | "clear" | "leaveTool">>) => void;
  clear: () => void;
  leaveTool: () => void;
}

const EMPTY: Marks = {
  mode: null,
  revision: null,
  marks: [],
  erased: [],
  pins: [],
  openPin: null,
  shape: SHAPES[0].id,
  extend: false,
  center: { x: 0.5, y: 0.5 },
  shrink: 1,
  peek: false,
};

const writtenPins = (pins: Pin[]) => pins.filter((pin) => pin.text.trim()).map((pin, at) => ({ ...pin, id: at + 1 }));

export const useEditSession = create<EditSession>((set) => ({
  ...EMPTY,
  color: "#ff2020",
  thickness: 0.012,
  // Keep the revision across tool changes and navigation, even when pins are renumbered.
  set: (patch) => set(patch.marks || patch.pins ? { ...patch, revision: Symbol() } : patch),
  clear: () => set(({ shrink }) => ({ ...EMPTY, shrink })),
  leaveTool: () =>
    set(({ pins }) => ({
      mode: null,
      openPin: null,
      erased: [],
      pins: writtenPins(pins),
    })),
}));

// Only the visible picture lives in the shared session. Chat unmounts the bar between pictures.
export function showAnnotations(drafts: ViewerAnnotations, key: string) {
  const { shrink } = useEditSession.getState();
  useEditSession.setState({ ...EMPTY, shrink, ...drafts.get(key) });
  drafts.delete(key);
  return () => {
    const { marks, pins, revision, clear } = useEditSession.getState();
    const written = writtenPins(pins);
    if (marks.length || written.length) drafts.set(key, { marks, pins: written, revision });
    clear();
  };
}

export function appliedAnnotations(drafts: ViewerAnnotations, key: string, revision: symbol | null) {
  if (!revision) return;
  if (drafts.get(key)?.revision === revision) drafts.delete(key);
  const current = useEditSession.getState();
  if (current.revision === revision) current.set({ marks: [], pins: [], openPin: null });
}
