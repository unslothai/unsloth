// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";

import type { OrderSummary } from "./clip-order";

export interface StopAsk {
  provider: string;
  clips: number;
  stop: () => void;
}

export function StopClipsDialog({ ask, onClose }: { ask: StopAsk | null; onClose: () => void }) {
  const several = (ask?.clips ?? 1) > 1;
  return (
    <AlertDialog open={ask !== null} onOpenChange={(open) => !open && onClose()}>
      <AlertDialogContent size="sm">
        <AlertDialogHeader>
          <AlertDialogTitle>{several ? "Stop following these clips?" : "Stop following this clip?"}</AlertDialogTitle>
          <AlertDialogDescription>
            {ask?.provider} cannot stop a clip it has started. It may still finish {several ? "them" : "it"} and charge
            you, and {several ? "they" : "it"} will not be saved here.
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Keep waiting</AlertDialogCancel>
          <AlertDialogAction
            variant="destructive"
            onClick={() => {
              ask?.stop();
              onClose();
            }}
          >
            Stop following
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

export interface OrderAsk extends OrderSummary {
  provider: string;
  clips: number;
  order: () => void;
}

export function OrderClipsDialog({ ask, onClose }: { ask: OrderAsk | null; onClose: () => void }) {
  return (
    <AlertDialog open={ask !== null} onOpenChange={(open) => !open && onClose()}>
      <AlertDialogContent size="sm">
        <AlertDialogHeader>
          <AlertDialogTitle>Order {ask?.what}?</AlertDialogTitle>
          <AlertDialogDescription>
            {ask?.provider} bills your account for {ask?.clips === 1 ? "this clip" : "each clip"}
            {ask?.price
              ? `, ${ask.price}${ask.clips === 1 ? "" : " for all of them"}`
              : ". It does not publish a price Studio can show"}
            .
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Cancel</AlertDialogCancel>
          <AlertDialogAction
            onClick={() => {
              ask?.order();
              onClose();
            }}
          >
            Order
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
