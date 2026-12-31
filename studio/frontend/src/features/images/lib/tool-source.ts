// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { WorkflowId } from "../workflows";

export const toolTakesStage = ({
  next,
  open,
  stageId,
  source,
}: {
  next: WorkflowId;
  open: WorkflowId;
  stageId: string | null;
  source: { id: string | null; onStage: boolean; aside: boolean } | null;
}): boolean =>
  next !== "create" &&
  stageId !== null &&
  !(source && (source.onStage || source.aside || next === open || source.id === stageId));

// Reference draws a new image, so picking a picture in the strip only shows it; the reference changes on an explicit use.
// The same with an uploaded picture on any tool: the strip has no tile to get it back from.
export const stripPickShowsOnly = (workflow: WorkflowId, holdsUpload: boolean): boolean =>
  workflow === "reference" || holdsUpload;

// During a run too where the strip only shows pictures: this is how to pick one for the queue.
export const offersStagePicture = ({
  pickShowsOnly,
  hasSource,
  sourceOnStage,
  generating,
}: {
  pickShowsOnly: boolean;
  hasSource: boolean;
  sourceOnStage: boolean;
  generating: boolean;
}): boolean => !sourceOnStage && (pickShowsOnly || (hasSource && !generating));

export interface ToolSource {
  image: string;
  galleryId: string | null;
}

const REMEMBERED = 8;

/**
 * The picture each tool works on. One that a person picked comes back when the tool is opened again, and when the one picked
 * after it is archived or deleted. One that the page took from the stage does not.
 */
export class ToolSources {
  private now: ToolSource | null = null;
  private at: WorkflowId = "create";
  private picked = false;
  /** Newest last. */
  private readonly kept = new Map<WorkflowId, ToolSource[]>();
  /** The picture that Create made after the pick: the tool opens with it, and with the pick again once it is gone. */
  private readonly newer = new Map<WorkflowId, string>();
  private readonly gone = new Set<string>();

  put(tool: WorkflowId, source: ToolSource | null, picked: boolean): void {
    const before = [...(this.kept.get(tool) ?? [])];
    if (this.at === tool && this.now && !before.includes(this.now)) before.push(this.now);
    this.at = tool;
    this.now = source;
    this.picked = picked && source !== null;
    if (!picked && source && this.newer.has(tool)) return;
    this.move(tool);
    if (!this.picked || !source || tool === "create") return;
    // Reference draws a new image from its pictures. The other tools change one picture, so they go on with the last one picked.
    if (tool !== "reference") for (const other of [...this.kept.keys()]) if (other !== "reference") this.move(other);
    this.kept.set(tool, [...before.filter(({ image }) => image !== source.image), source].slice(-REMEMBERED));
  }

  /** Another picture was added beside the one in use: a person who does that means to work with both. */
  keep(tool: WorkflowId): void {
    if (!this.picked) this.put(tool, this.now, true);
  }

  /** The picture that was picked for this tool, if it is still there. */
  own(tool: WorkflowId): ToolSource | null {
    const newer = this.newer.get(tool);
    if (newer !== undefined && this.isThere(newer)) return null;
    return this.kept.get(tool)?.filter(({ galleryId }) => this.isThere(galleryId)).at(-1) ?? null;
  }

  /** A tool was opened. Returns its own picture if there is one to put back; else a picked one that came along stays with it. */
  open(tool: WorkflowId): ToolSource | null {
    if (this.at === tool) return null;
    this.at = tool;
    if (tool === "create") return null;
    const own = this.own(tool);
    if (own) {
      this.now = own;
      this.picked = true;
      this.newer.delete(tool);
    } else if (this.picked && this.now && !this.newer.has(tool)) this.kept.set(tool, [this.now]);
    return own;
  }

  /** The picture this tool works on was archived or deleted. Returns the one picked before it. */
  back(tool: WorkflowId): ToolSource | null {
    this.kept.set(tool, (this.kept.get(tool) ?? []).filter(({ galleryId }) => this.isThere(galleryId)));
    this.now = this.own(tool);
    if (this.now) this.newer.delete(tool);
    this.picked = this.now !== null;
    return this.now;
  }

  /** The loaded model cannot do the open tool: its picture goes along to the next one. */
  move(tool: WorkflowId): void {
    this.kept.delete(tool);
    this.newer.delete(tool);
  }

  /** A result is on the stage. Upscale starts from any; the other tools that change a picture from one that Create made while it was open. */
  finished(galleryId: string, madeBy: WorkflowId, open: WorkflowId): void {
    this.move("upscale");
    if (madeBy !== "create" || open !== "create") return;
    for (const tool of this.kept.keys()) if (tool !== "reference") this.newer.set(tool, galleryId);
  }

  /** A deleted picture is archived first and then leaves the list, so what was seen archived stays gone until it is restored. */
  seen(items: readonly { id: string; archived?: boolean }[]): void {
    if (this.kept.size === 0 && this.gone.size === 0) return;
    const ids = new Set([...[...this.kept.values()].flat().map(({ galleryId }) => galleryId), ...this.newer.values()].map((id) => `image:${id}`));
    for (const { id, archived } of items) {
      if (!archived) this.gone.delete(id);
      else if (ids.has(id)) this.gone.add(id);
    }
  }

  private isThere(galleryId: string | null): boolean {
    return galleryId === null || !this.gone.has(`image:${galleryId}`);
  }
}
