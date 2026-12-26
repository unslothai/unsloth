// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { type Pin, type Point, SHAPES, type ShapeId, type Stroke } from "./edit-geometry";

export type EditMode = "markup" | "comment" | "erase" | "resize";

interface Marks {
  mode: EditMode | null;
  marks: Stroke[];
  erased: Stroke[];
  pins: Pin[];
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

export const useEditSession = create<EditSession>((set) => ({
  ...EMPTY,
  color: "#ff2020",
  thickness: 0.012,
  set: (patch) => set(patch),
  // The picture's layer owns the scale: a clear after it was set would show an extended canvas too large.
  clear: () => set(({ shrink }) => ({ ...EMPTY, shrink })),
  leaveTool: () =>
    set(({ pins }) => ({
      mode: null,
      openPin: null,
      erased: [],
      pins: pins.filter((pin) => pin.text.trim()).map((pin, at) => ({ ...pin, id: at + 1 })),
    })),
}));
