// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Never measures content; inner wrapper needs min-h-0, overflow hidden.

import { cn } from "@/lib/utils";
import * as React from "react";

type UnmeasuredCollapsibleContextValue = {
  open: boolean;
  disabled?: boolean;
  contentId: string;
  onOpenToggle: () => void;
};

const UnmeasuredCollapsibleContext =
  React.createContext<UnmeasuredCollapsibleContextValue | null>(null);

function useUnmeasuredCollapsibleContext(consumer: string) {
  const context = React.useContext(UnmeasuredCollapsibleContext);
  if (!context) {
    throw new Error(`\`${consumer}\` must be used within \`UnmeasuredCollapsible\``);
  }
  return context;
}

function getState(open: boolean) {
  return open ? "open" : "closed";
}

type UnmeasuredCollapsibleProps = Omit<
  React.ComponentPropsWithoutRef<"div">,
  "onToggle"
> & {
  open?: boolean;
  defaultOpen?: boolean;
  disabled?: boolean;
  onOpenChange?: (open: boolean) => void;
};

const UnmeasuredCollapsible = React.forwardRef<
  HTMLDivElement,
  UnmeasuredCollapsibleProps
>(
  (
    {
      open: openProp,
      defaultOpen = false,
      disabled,
      onOpenChange,
      children,
      ...props
    },
    forwardedRef,
  ) => {
    const [uncontrolledOpen, setUncontrolledOpen] = React.useState(defaultOpen);
    const isControlled = openProp !== undefined;
    const open = isControlled ? openProp : uncontrolledOpen;
    const contentId = React.useId();

    // A ref can hold an abandoned render's `open`.
    const onOpenToggle = React.useCallback(() => {
      const next = !open;
      if (!isControlled) {
        setUncontrolledOpen(next);
      }
      onOpenChange?.(next);
    }, [open, isControlled, onOpenChange]);

    const context = React.useMemo<UnmeasuredCollapsibleContextValue>(
      () => ({ open, disabled, contentId, onOpenToggle }),
      [open, disabled, contentId, onOpenToggle],
    );

    return (
      <UnmeasuredCollapsibleContext.Provider value={context}>
        <div
          data-slot="collapsible"
          data-state={getState(open)}
          data-disabled={disabled ? "" : undefined}
          {...props}
          ref={forwardedRef}
        >
          {children}
        </div>
      </UnmeasuredCollapsibleContext.Provider>
    );
  },
);
UnmeasuredCollapsible.displayName = "UnmeasuredCollapsible";

const UnmeasuredCollapsibleTrigger = React.forwardRef<
  HTMLButtonElement,
  React.ComponentPropsWithoutRef<"button">
>(({ onClick, ...props }, forwardedRef) => {
  const context = useUnmeasuredCollapsibleContext("UnmeasuredCollapsibleTrigger");
  return (
    <button
      type="button"
      aria-controls={context.contentId}
      aria-expanded={context.open || false}
      data-slot="collapsible-trigger"
      data-state={getState(context.open)}
      data-disabled={context.disabled ? "" : undefined}
      disabled={context.disabled}
      {...props}
      ref={forwardedRef}
      onClick={(event) => {
        onClick?.(event);
        if (!event.defaultPrevented) {
          context.onOpenToggle();
        }
      }}
    />
  );
});
UnmeasuredCollapsibleTrigger.displayName = "UnmeasuredCollapsibleTrigger";

type UnmeasuredCollapsibleContentProps = React.ComponentPropsWithoutRef<"div"> & {
  closeDurationMs?: number;
  forceMount?: boolean;
};

const DEFAULT_CLOSE_DURATION_MS = 200;

// Timer is armed before `0fr` commits; add margin.
export const CLOSE_FALLBACK_MARGIN_MS = 50;

const UnmeasuredCollapsibleContent = React.forwardRef<
  HTMLDivElement,
  UnmeasuredCollapsibleContentProps
>(
  (
    {
      className,
      children,
      closeDurationMs = DEFAULT_CLOSE_DURATION_MS,
      forceMount,
      ...props
    },
    forwardedRef,
  ) => {
    const context = useUnmeasuredCollapsibleContext("UnmeasuredCollapsibleContent");
    const open = context.open;

    const [mounted, setMounted] = React.useState(open);
    const [expanded, setExpanded] = React.useState(open);
    const nodeRef = React.useRef<HTMLDivElement>(null);
    const composedRef = React.useCallback(
      (node: HTMLDivElement | null) => {
        nodeRef.current = node;
        if (typeof forwardedRef === "function") {
          forwardedRef(node);
        } else if (forwardedRef) {
          forwardedRef.current = node;
        }
      },
      [forwardedRef],
    );

    // Two frames at 0fr before 1fr, or it snaps open.
    React.useEffect(() => {
      if (open) {
        setMounted(true);
        let inner = 0;
        const outer = requestAnimationFrame(() => {
          inner = requestAnimationFrame(() => setExpanded(true));
        });
        return () => {
          cancelAnimationFrame(outer);
          cancelAnimationFrame(inner);
        };
      }
      setExpanded(false);
      return undefined;
    }, [open]);

    React.useEffect(() => {
      if (open || !mounted) {
        return undefined;
      }
      const node = nodeRef.current;
      const finish = () => setMounted(false);
      const onTransitionEnd = (event: TransitionEvent) => {
        if (event.target === node && event.propertyName === "grid-template-rows") {
          finish();
        }
      };
      node?.addEventListener("transitionend", onTransitionEnd);
      const timeout = window.setTimeout(finish, closeDurationMs + CLOSE_FALLBACK_MARGIN_MS);
      return () => {
        node?.removeEventListener("transitionend", onTransitionEnd);
        window.clearTimeout(timeout);
      };
    }, [open, mounted, closeDurationMs]);

    const present = forceMount || mounted;

    return (
      <div
        data-slot="collapsible-content"
        data-state={getState(open)}
        data-disabled={context.disabled ? "" : undefined}
        id={context.contentId}
        hidden={!present}
        {...props}
        ref={composedRef}
        className={cn(
          // `[hidden]` loses to any `display`.
          present ? "grid" : "hidden",
          "transition-[grid-template-rows]",
          // Bare `1fr` makes WebKit keep the old height on reflow growth.
          expanded ? "grid-rows-[minmax(0,1fr)]" : "grid-rows-[minmax(0,0fr)]",
          className,
        )}
      >
        <div className="min-h-0 min-w-0 overflow-hidden supports-[overflow:clip]:overflow-x-visible supports-[overflow:clip]:overflow-y-clip">{present && children}</div>
      </div>
    );
  },
);
UnmeasuredCollapsibleContent.displayName = "UnmeasuredCollapsibleContent";

export {
  UnmeasuredCollapsible,
  UnmeasuredCollapsibleContent,
  UnmeasuredCollapsibleTrigger,
};
