// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Spinner } from "@/components/ui/spinner";
import { formatBytes } from "@/features/hub/lib/format";
import { freedBytes } from "../lib/freed-bytes";
import {
  type CachedCopyInfo,
  type OrphanCompanions,
  deleteCachedModel,
  fetchOrphanCompanions,
} from "../inventory";
import { useHfTokenStore } from "@/features/hub/stores/hf-token-store";
import { toast } from "@/lib/toast";
import { memo, useCallback, useEffect, useState } from "react";

/** Every row is opt-in; removal uses the normal delete endpoint's shared-asset guard. */
/** Keyed per cache root: a repo cached twice needs two distinct rows. */
const companionIdentity = (companion: CachedCopyInfo) =>
  `${companion.repo_id}\u0000${companion.cache_path ?? ""}`;

export const FreeUpSpaceDialog = memo(function FreeUpSpaceDialog({
  open,
  onOpenChange,
  onChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onChange?: () => void;
}) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [companions, setCompanions] = useState<CachedCopyInfo[]>([]);
  const [unread, setUnread] = useState<Partial<Omit<OrphanCompanions, "companions">>>({});
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [deleting, setDeleting] = useState(false);
  const hfToken = useHfTokenStore((s) => s.token);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const result = await fetchOrphanCompanions();
      setCompanions(result.companions);
      setUnread(result);
      // Empty, not everything: every row in this delete dialog is opt-in.
      setSelected(new Set());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setCompanions([]);
      setUnread({});
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (open) void refresh();
  }, [open, refresh]);

  const selectedCompanions = companions.filter((c) => selected.has(companionIdentity(c)));
  const shared = unread.shared_files;
  const selectedBytes = freedBytes(companions, shared, (at) =>
    selected.has(companionIdentity(companions[at])),
  );
  const sharedBytes = freedBytes([], shared, () => true);

  const runDelete = useCallback(async () => {
    setDeleting(true);
    const removed = new Set<CachedCopyInfo>();
    try {
      for (const companion of selectedCompanions) {
        try {
          await deleteCachedModel(
            companion.repo_id,
            undefined,
            hfToken || undefined,
            companion.cache_path ?? undefined,
            true,
          );
          removed.add(companion);
        } catch (e) {
          toast.error(`Could not remove ${companion.repo_id}`, {
            description: e instanceof Error ? e.message : String(e),
          });
        }
      }
    } finally {
      setDeleting(false);
    }
    if (removed.size > 0) {
      const freed = freedBytes(companions, shared, (at) => removed.has(companions[at]));
      toast.success(
        `Removed ${removed.size} unused asset${removed.size === 1 ? "" : "s"}, freeing ${formatBytes(freed)}`,
      );
      onChange?.();
    }
    onOpenChange(false);
  }, [companions, hfToken, onChange, onOpenChange, selectedCompanions, shared]);

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-[calc(520px*var(--ui-space-scale,1))]">
        <DialogHeader>
          <DialogTitle>Free up space</DialogTitle>
          <DialogDescription>
            Shared model assets, such as text encoders, VAE and tokenizers, that no installed
            model needs any more. Anything that a model on this device still needs, including the
            models in your own folders, is not listed and cannot be removed here.
          </DialogDescription>
        </DialogHeader>
        {loading ? (
          <div className="flex items-center gap-2 py-6 text-ui-13 text-muted-foreground">
            <Spinner /> Checking what is still in use…
          </div>
        ) : error ? (
          <p className="py-6 text-ui-13 text-destructive">{error}</p>
        ) : unread.withheld ? (
          <p className="py-6 text-ui-13 text-muted-foreground [overflow-wrap:anywhere]" data-testid="free-up-space-withheld">
            Unsloth cannot read {unread.unread_folders?.join(", ")} now. A model there may need any
            of these files, so none are listed. Connect the drive, or remove the folder from your
            model folders.
          </p>
        ) : companions.length === 0 ? (
          <p className="py-6 text-ui-13 text-muted-foreground" data-testid="free-up-space-empty">
            Nothing to clean up. Every cached asset is still needed by a model you have
            installed.
          </p>
        ) : (
          <ul className="flex max-h-[calc(260px*var(--ui-space-scale,1))] flex-col gap-1 overflow-y-auto py-1">
            {companions.map((companion, index) => (
              <li
                key={companionIdentity(companion)}
                className="flex items-center gap-3 rounded-md px-2 py-2 hover:bg-muted/50"
              >
                <Checkbox
                  id={`orphan-${index}`}
                  checked={selected.has(companionIdentity(companion))}
                  onCheckedChange={(checked) =>
                    setSelected((prev) => {
                      const next = new Set(prev);
                      if (checked) next.add(companionIdentity(companion));
                      else next.delete(companionIdentity(companion));
                      return next;
                    })
                  }
                />
                <label
                  htmlFor={`orphan-${index}`}
                  className="min-w-0 flex-1 cursor-pointer truncate text-ui-13"
                >
                  {companion.repo_id}
                </label>
                <span className="shrink-0 text-ui-12p5 text-muted-foreground">
                  {formatBytes(companion.size_bytes)}
                </span>
              </li>
            ))}
          </ul>
        )}
        {!loading && !error && sharedBytes > 0 ? (
          <p className="text-ui-12p5 text-muted-foreground" data-testid="free-up-space-shared">
            Some of these share files on the disk ({formatBytes(sharedBytes)}). A shared file is
            freed when you remove every asset that uses it.
          </p>
        ) : null}
        {!loading && !error && !unread.withheld && unread.unread_folders?.length ? (
          <p className="text-ui-12p5 text-muted-foreground [overflow-wrap:anywhere]" data-testid="free-up-space-unread">
            Not checked, because Unsloth cannot read it: {unread.unread_folders.join(", ")}
          </p>
        ) : null}
        <DialogFooter>
          <Button
            variant="ghost"
            disabled={deleting}
            onClick={() => onOpenChange(false)}
          >
            Cancel
          </Button>
          <Button
            variant="destructive"
            disabled={deleting || selectedCompanions.length === 0}
            onClick={() => void runDelete()}
            data-testid="free-up-space-confirm"
          >
            {deleting
              ? "Removing…"
              : `Remove ${formatBytes(selectedBytes)}`}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
});
