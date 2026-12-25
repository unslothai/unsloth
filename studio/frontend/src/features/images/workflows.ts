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
  create: "Describe the picture you want",
  edit: "Say what to change",
  transform: "Describe how the picture should look",
  inpaint: "Describe what goes in the painted area",
  extend: "Describe what fills the new space",
  upscale: "Describe the picture, to guide the new detail",
  reference: "Describe the new picture",
};

export const WORKFLOW_EXAMPLE_PROMPTS: Record<WorkflowId, readonly string[]> = {
  create: [
    "A cozy wooden cabin on a snowy mountain at dusk, warm light glowing from the windows, pine trees and gently falling snow. Cinematic photo, soft golden light.",
    "Studio portrait of an elderly fisherman in a yellow raincoat, weathered face, soft side light, dark background, 85mm photo.",
    "Isometric illustration of a tiny ramen shop on a rainy night, neon sign, steam rising, warm colors against deep blue.",
    "A glass perfume bottle on wet black stone, water droplets, a single beam of light, minimal product photo.",
    "Paper cut art of a whale swimming over a sleeping town, layered blue paper, soft shadows.",
  ],
  edit: [
    "Make the sky a bright sunset orange and add a red kite flying above the trees.",
    "Change the season to winter with fresh snow on the ground, and keep everything else as it is.",
    "Remove the people in the background.",
  ],
  transform: [
    "Turn this into a watercolor painting with soft pastel colors and loose, visible brush strokes.",
    "The same scene as a 1980s anime film still, clean lines and flat, rich colors.",
    "The same scene as a detailed pencil sketch on cream paper.",
  ],
  inpaint: [
    "A fluffy orange cat curled up asleep in the painted area, soft window light, realistic fur.",
    "A vase of fresh white tulips in the painted area, matching the light of the room.",
  ],
  extend: [
    "Continue the scene outward with more sandy beach, gentle waves and palm trees under a clear blue sky.",
    "Continue the room outward with matching walls, floor and light.",
  ],
  upscale: [
    "Sharp, highly detailed photo with crisp textures, clean edges and natural colors.",
  ],
  reference: [
    "The character from the reference exploring a neon lit city street at night, cinematic lighting.",
    "The object from the reference on a sunlit marble table, minimal product photo.",
  ],
};
