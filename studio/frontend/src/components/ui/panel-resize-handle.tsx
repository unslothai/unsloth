// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client"

import * as React from "react"

import { cn } from "@/lib/utils"
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip"
import { getClientPlatform } from "@/components/tauri/window-titlebar"
import { PANEL_RESIZE_SCOPED_VARS_ENABLED } from "@/components/ui/panel-resize-recalc-flags"
import { acquireDragOverlay, releaseDragOverlay } from "@/components/ui/panel-drag-overlay"

const DRAG_SLOP = 4
const CLICK_COMPAT_WINDOW_MS = 300
const DOUBLE_CLICK_MS = 250
const RESIZE_STEP = 16

type DragState = {
  startX: number
  startWidth: number
  moved: boolean
  second: boolean
}

export type PanelResizeHandleProps = {
  edge: "left" | "right"
  open: boolean
  width: number
  stored: number
  min: number
  max: number
  clamp: (px: number) => number
  setWidth: (px: number) => void
  resetWidth: () => void
  onToggle: () => void
  target: () => HTMLElement | null
  cssVar: string
  measure: () => number
  /** Widths are layout px, painted times this. */
  scale?: number
  label: string
  toggleLabel: string
  collapseHint?: string
  expandHint?: string
  dragHint?: string
  shortcut?: string
  hideTooltip?: boolean
  onHoverChange?: (hovered: boolean) => void
  dataSlot?: string
  className?: string
  rootVar?: string
  /** Scoped cssVar target (PANEL_RESIZE_SCOPED_VARS_ENABLED); must hold all consumers. */
  scopedTarget?: () => HTMLElement | null
  rootVarTargets?: () => HTMLElement[]
}

export function PanelResizeHandle({
  edge,
  open,
  width,
  stored,
  min,
  max,
  clamp,
  setWidth,
  resetWidth,
  onToggle,
  target,
  cssVar,
  measure,
  scale = 1,
  label,
  toggleLabel,
  collapseHint,
  expandHint,
  dragHint,
  shortcut,
  onHoverChange,
  hideTooltip = false,
  dataSlot = "panel-resize-handle",
  className,
  rootVar,
  scopedTarget,
  rootVarTargets,
}: PanelResizeHandleProps) {
  const ref = React.useRef<HTMLButtonElement>(null)
  const dragRef = React.useRef<DragState | null>(null)
  const [dragging, setDragging] = React.useState(false)
  const [hovered, setHovered] = React.useState(false)
  const [focused, setFocused] = React.useState(false)
  const [isMacPlatform] = React.useState(() => getClientPlatform().includes("mac"))
  const hint = shortcut ? shortcut.replace("Mod", isMacPlatform ? "⌘" : "Ctrl+") : null

  const targetRef = React.useRef<HTMLElement | null>(null)
  const frameRef = React.useRef(0)
  const pendingRef = React.useRef(0)
  const rawRef = React.useRef(0)
  // A timestamp can't go stale when swallowing the compat click.
  const handledAtRef = React.useRef(0)
  const committedRef = React.useRef(width)
  React.useEffect(() => {
    committedRef.current = width
  }, [width])
  const scaleRef = React.useRef(scale)
  React.useEffect(() => {
    scaleRef.current = scale
  }, [scale])

  const toggleRef = React.useRef(onToggle)
  React.useEffect(() => {
    toggleRef.current = onToggle
  }, [onToggle])
  const clickRef = React.useRef(0)
  const takeClick = React.useCallback(() => {
    const waiting = clickRef.current !== 0
    window.clearTimeout(clickRef.current)
    clickRef.current = 0
    return waiting
  }, [])

  const rootTargetsRef = React.useRef<HTMLElement[]>([])
  const overlayHeldRef = React.useRef(false)

  const paint = React.useCallback(
    (value: string) => {
      targetRef.current?.style.setProperty(cssVar, value)
      if (rootVar) {
        for (const el of rootTargetsRef.current) {
          el.style.setProperty(rootVar, value)
        }
      }
    },
    [cssVar, rootVar],
  )

  const paintWidth = React.useCallback(
    (px: number) => {
      pendingRef.current = px
      if (frameRef.current) return
      frameRef.current = requestAnimationFrame(() => {
        frameRef.current = 0
        paint(`${pendingRef.current * scaleRef.current}px`)
      })
    },
    [paint],
  )

  const endDrag = React.useCallback(() => {
    if (dragRef.current) handledAtRef.current = Date.now()
    dragRef.current = null
    if (frameRef.current) {
      cancelAnimationFrame(frameRef.current)
      frameRef.current = 0
    }
    paint(`${committedRef.current * scaleRef.current}px`)
    if (rootVar) {
      for (const el of rootTargetsRef.current) el.style.removeProperty(rootVar)
    }
    rootTargetsRef.current = []
    targetRef.current?.removeAttribute("data-resizing")
    targetRef.current = null
    setDragging(false)
    if (overlayHeldRef.current) {
      overlayHeldRef.current = false
      releaseDragOverlay()
    }
  }, [paint, rootVar])

  const handlePointerDown = (event: React.PointerEvent<HTMLButtonElement>) => {
    if (event.button !== 0) return
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    targetRef.current =
      (PANEL_RESIZE_SCOPED_VARS_ENABLED && scopedTarget?.()) || target()
    rootTargetsRef.current = !rootVar
      ? []
      : PANEL_RESIZE_SCOPED_VARS_ENABLED
        ? (rootVarTargets?.() ?? [])
        : [document.documentElement]
    const start = open ? width : measure()
    dragRef.current = { startX: event.clientX, startWidth: start, moved: false, second: takeClick() }
    pendingRef.current = start
    rawRef.current = start
    targetRef.current?.setAttribute("data-resizing", "true")
    setDragging(true)
    overlayHeldRef.current = true
    acquireDragOverlay()
  }

  const handlePointerMove = (event: React.PointerEvent<HTMLButtonElement>) => {
    const drag = dragRef.current
    if (!drag) return
    const delta = (edge === "left" ? -1 : 1) * (event.clientX - drag.startX)
    if (!drag.moved && Math.abs(delta) < DRAG_SLOP) return
    drag.moved = true

    const next = drag.startWidth + delta / scaleRef.current
    rawRef.current = next
    if (!open) {
      if (next >= min) {
        paintWidth(clamp(next))
        onToggle()
      }
      return
    }
    paintWidth(clamp(next))
  }

  const handlePointerUp = (event: React.PointerEvent<HTMLButtonElement>) => {
    const drag = dragRef.current
    if (!drag) return
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId)
    }
    endDrag()

    if (!drag.moved) {
      if (drag.second) resetWidth()
      else if (!open) onToggle()
      else
        clickRef.current = window.setTimeout(() => {
          clickRef.current = 0
          toggleRef.current()
        }, DOUBLE_CLICK_MS)
      return
    }
    if (!open) return
    // An outward pull past the cap must not lower the stored preference.
    if (stored > max && rawRef.current >= max) return
    // Commit the requested, uncapped width so narrow windows keep the preference.
    setWidth(rawRef.current)
  }

  const handleKeyDown = (event: React.KeyboardEvent<HTMLButtonElement>) => {
    if (event.key === "Enter" || event.key === " ") {
      // Arming the click guard here would swallow the next AT click.
      event.preventDefault()
      onToggle()
      return
    }
    const outward = edge === "left" ? "ArrowLeft" : "ArrowRight"
    const inward = edge === "left" ? "ArrowRight" : "ArrowLeft"
    if (event.key === outward || event.key === inward) {
      event.preventDefault()
      if (!open) {
        if (event.key === outward) onToggle()
        return
      }
      if (event.key === outward && stored > max && width >= max) return
      setWidth(width + (event.key === outward ? RESIZE_STEP : -RESIZE_STEP))
      return
    }
    if (event.key === "Home") {
      event.preventDefault()
      resetWidth()
    }
  }

  React.useEffect(() => endDrag, [endDrag])
  React.useEffect(() => () => void takeClick(), [takeClick])

  const handle = (
    <button
          ref={ref}
          type="button"
          data-slot={dataSlot}
          data-dragging={dragging || undefined}
          aria-label={open ? label : toggleLabel}
          {...(open ? { "aria-orientation": "vertical" as const } : {})}
          {...(open
            ? { "aria-valuenow": width, "aria-valuemin": min, "aria-valuemax": max }
            : {})}
          role={open ? "separator" : "button"}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={endDrag}
          onLostPointerCapture={() => {
            if (dragRef.current) endDrag()
          }}
          onKeyDown={handleKeyDown}
          onClick={() => {
            // Switch and voice control click without pointer or key events.
            if (Date.now() - handledAtRef.current < CLICK_COMPAT_WINDOW_MS) return
            onToggle()
          }}
          onPointerEnter={() => {
            setHovered(true)
            onHoverChange?.(true)
          }}
          onPointerLeave={() => {
            setHovered(false)
            onHoverChange?.(false)
          }}
          onFocus={(event) => setFocused(event.target.matches(":focus-visible"))}
          onBlur={() => setFocused(false)}
          className={cn(
            "absolute inset-y-0 z-30 hidden w-2 touch-none select-none sm:block",
            edge === "left" ? "-left-1" : "-right-1",
            open
              ? "cursor-col-resize!"
              : edge === "left"
                ? "cursor-w-resize!"
                : "cursor-e-resize!",
            "after:absolute after:inset-y-0 after:w-px after:bg-transparent after:transition-colors after:duration-150",
            edge === "left" ? "after:left-1" : "after:right-1",
            "hover:after:bg-sidebar-ring/25 data-dragging:after:bg-sidebar-ring/25",
            "focus-visible:outline-none focus-visible:after:bg-sidebar-ring/60",
            className,
          )}
        />
  )

  if (hideTooltip) {
    return handle
  }

  return (
    <Tooltip open={(hovered || focused) && !dragging}>
      <TooltipTrigger asChild>{handle}</TooltipTrigger>
      <TooltipContent
        side={edge === "left" ? "left" : "right"}
        align="center"
        className="tooltip-compact"
      >
        <span className="flex flex-col gap-px">
          <span>
            {open ? collapseHint : expandHint}
            {hint ? ` ${hint}` : ""}
          </span>
          <span className="opacity-70">{dragHint}</span>
        </span>
      </TooltipContent>
    </Tooltip>
  )
}
