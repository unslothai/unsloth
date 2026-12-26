// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Edit03Icon,
  MagicWand01Icon,
  ZoomInAreaIcon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
// Relative with .ts: the node tests import this file and cannot resolve @/.
import { ExpandArrowsIcon } from "../../lib/expand-icons.ts";
import { AiImageIcon } from "../../lib/hugeicons-derived.ts";
import { ImagesIcon } from "../../lib/hugeicons-derived.ts";
import { PaintbrushIcon } from "../../lib/paintbrush-icon.ts";

export type WorkflowId =
  | "create"
  | "transform"
  | "inpaint"
  | "extend"
  | "upscale"
  | "reference"
  | "edit";

/** `requires` is the backend workflow id the loaded model must support; null = always. */
export const WORKFLOW_TABS: Array<{
  id: WorkflowId;
  label: string;
  heading?: string;
  requires: string | null;
  icon: IconSvgElement;
  hint: string;
}> = [
  {
    id: "create",
    label: "Create",
    heading: "Create images",
    requires: null,
    // Not the pencil: that is the sidebar's New chat icon.
    icon: AiImageIcon,
    hint: "Generate images from prompts",
  },
  {
    id: "edit",
    label: "Edit",
    icon: Edit03Icon,
    requires: "edit",
    hint: "Change an image with an instruction",
  },
  {
    id: "transform",
    label: "Transform",
    icon: MagicWand01Icon,
    requires: "img2img",
    hint: "Redraw an image from your prompt",
  },
  {
    id: "inpaint",
    label: "Inpaint",
    icon: PaintbrushIcon,
    requires: "inpaint",
    hint: "Regenerate a painted region",
  },
  {
    id: "extend",
    label: "Extend",
    icon: ExpandArrowsIcon,
    requires: "outpaint",
    hint: "Grow the canvas and fill the edges",
  },
  {
    id: "upscale",
    label: "Upscale",
    icon: ZoomInAreaIcon,
    requires: "upscale",
    hint: "Enlarge and re-detail an image",
  },
  {
    id: "reference",
    label: "Reference",
    icon: ImagesIcon,
    requires: "reference",
    hint: "Generate guided by a reference image",
  },
];

/** Create and Edit only: the others need a strength or mask, which servers' /images/edits do not take uniformly. */
export const CONNECTION_WORKFLOWS: readonly WorkflowId[] = ["create", "edit"];

export function workflowTabsFor(workflows: readonly string[]): WorkflowId[] {
  return WORKFLOW_TABS.filter((tab) => workflows.includes(tab.requires ?? "txt2img")).map((tab) => tab.id);
}

/** The tabs the run target can do; null offers all, since nothing is loaded yet. A provider names no workflows. */
export function offeredWorkflows(
  connection: { workflows: readonly string[] | null } | null,
  loaded: readonly string[] | null,
): WorkflowId[] | null {
  if (connection) return connection.workflows ? workflowTabsFor(connection.workflows) : [...CONNECTION_WORKFLOWS];
  return loaded && workflowTabsFor(loaded);
}

export const BACKEND_WORKFLOW_RECIPE_LABELS: Record<string, string> = {
  txt2img: "Create",
  img2img: "Transform",
  edit: "Edit",
  inpaint: "Inpaint",
  outpaint: "Extend",
  upscale: "Upscale",
  reference: "Reference",
  controlnet: "ControlNet",
  resize: "Resize",
  cutout: "Remove background",
  markup: "Markup",
  erase: "Erase",
};

export function madeByHand(image: { workflow?: string | null }): boolean {
  return ["resize", "cutout", "markup", "erase"].includes(image.workflow ?? "");
}

export function recipeWorkflowLabel(workflow: string | null | undefined): string {
  if (!workflow || workflow === "txt2img") return "Create";
  return BACKEND_WORKFLOW_RECIPE_LABELS[workflow] ?? workflow;
}

export function recipeWorkflowTab(workflow: string | null | undefined): WorkflowId {
  return WORKFLOW_TABS.find((t) => t.requires === workflow)?.id ?? "create";
}

export const WORKFLOW_PLACEHOLDERS: Record<WorkflowId, string> = {
  create: "Describe your picture",
  edit: "Say what to change",
  transform: "Describe how the picture should look",
  inpaint: "Paint an area, then describe the change",
  extend: "Describe the new space",
  upscale: "Describe the picture, to guide the new detail",
  reference: "Describe the new picture",
};

export const WORKFLOW_SLOTS: Record<
  Exclude<WorkflowId, "create">,
  { before: string; after?: string }
> = {
  edit: { before: "Change", after: "so that…" },
  transform: { before: "Turn", after: "into…" },
  inpaint: { before: "Repaint part of" },
  extend: { before: "Grow", after: "past its edges" },
  upscale: { before: "Sharpen", after: "with more detail" },
  reference: { before: "Make a new picture from" },
};

/** The same while a tool shows an example: it can be worked on, or swapped. */
export const EXAMPLE_SLOTS: typeof WORKFLOW_SLOTS = {
  edit: { before: "Change this example, or" },
  transform: { before: "Turn this example, or", after: "into…" },
  inpaint: { before: "Paint this example, or" },
  extend: { before: "Grow this example, or" },
  upscale: { before: "Sharpen this example, or" },
  reference: { before: "Start from this example, or" },
};
