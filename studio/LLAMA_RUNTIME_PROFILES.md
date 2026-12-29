# Downgrading Studio with saved llama.cpp runtime profiles

Runtime profiles are remembered per model (including its GGUF variant) and account.
A release from before runtime profiles cannot honor a named profile. If that
release saves other settings for the same model, it may replace the saved row
and discard the runtime choice. Reinstalling the newer release cannot recover
a choice that the older release discarded.

Use a separate Studio data directory for the older release if possible. Do not
point two running Studio backends at the same writable data directory.

## Before downgrading

1. The installation owner must record whether model auto-switching is enabled,
   then turn it off and coordinate the downgrade with all affected accounts.
   Only the owner can read or change the installation's auto-switch setting.
   Stop model work. Do not use a model that requires a named runtime on a
   release that does not support it.
2. Before switching accounts or downgrading, have each affected account holder
   record their complete current Run Settings in their existing browser profile,
   including named sets, which quantizations select each set, pins, and any
   unsaved or browser-only settings they intend to retain. Switching accounts in
   the same browser profile clears account-local named sets, selections and pins;
   authenticated server overrides alone cannot reconstruct that browser state.
   Use a separate persistent browser profile for each account, or have each
   account holder perform the backup and recovery in their existing profile.
   Do not switch away before completing the current account's backup.
   In the newer release, sign in to each account whose settings you want to
   retain. For each affected GGUF model, record the exact model and quantization,
   runtime label, catalog distribution and build or revision, accelerator
   (such as Vulkan or ROCm), selected GPU identities, GPU index kind, and any custom
   tensor-split ratios. Keep the record outside
   Studio's data directory.
3. While signed in to each affected account, use the authenticated, read-only
   Studio endpoint `GET /api/settings/openai-auto-switch/overrides` in the
   newer release and record that account's response separately. The response's
   `overrides` object maps only the signed-in account's model identifiers to
   saved rows; an owner response does not include other accounts' rows. Record
   each exact key that has a `llama_runtime_id` and its value, including explicit
   `default`. A missing field is not an explicit Default selection;
   the "Saved runtime or Default" selector placeholder cannot tell them apart.
   Keep this record private; model identifiers can include local filesystem
   paths. Do not copy authentication headers or tokens into the backup.
4. Shut down Studio before switching versions. Avoid saving model settings in
   the older release if you intend to reuse the same data directory.

## After returning to the newer release

1. The installation owner must keep auto-switching off until every affected
   account completes recovery. In each account, confirm you are signed in to
   the same account that supplied the backup. Use its existing browser profile
   where possible, and record its complete current browser-local settings before
   switching to another account. Use the pre-downgrade record to identify
   missing sets, memberships and pins; preserve intentional changes made in the
   older release. Use the same model and GGUF
   variant for each recorded preference; do not apply a preference to a
   different quantization by name.
   This procedure requires a release where named runtime profiles are enabled.
   If the feature is gated off, wait until it becomes available.
2. For eligible GGUF models, open Run Settings with the inference engine set to
   Auto. Compare the saved value from the read-only endpoint with the record.
   If it already matches, leave it alone. Before changing it, check whether
   other quantizations select the same named Run Settings set. Saving or loading
   with a shared set propagates its full configuration to those quantizations.
   To recover just one quantization, first record its **complete current Run
   Settings**, including the authenticated override row and any unsaved or
   browser-only settings you intend to keep. Separately record the other
   quantizations' settings and whether the restored quantization is pinned
   with "Always load with these settings". Do not rename or delete the
   shared set: the name editor renames an existing set rather than copying it.
   Unpin only the affected quantization, then choose Default. This replaces or
   forgets that quantization's remembered settings, so do not proceed unless you can
   reconstruct its complete current configuration and have room for a new set.
   Re-enter the current settings in the editor before saving or loading.
   Keep the original set and its other quantizations unchanged.
   Select the recorded runtime in the llama.cpp runtime selector. Runtime reselection may prompt to reset
   GPU IDs, index kind and tensor split. Revalidate the recorded placement for
   the selected runtime; restore compatible GPU identities, index kind and
   custom tensor-split ratios before saving. If you isolated a quantization,
   save the edited Default as a new, uniquely named Run Settings set and
   confirm it is selected for this quantization; re-pin it only if it was
   pinned before. If the recovered configuration is entirely Default and
   requires only an explicit stock runtime selection, save that explicit
   Default without a named set and verify it in the override response.
   If saving fails, keep auto-switching off and recover from the current
   configuration record rather than loading with Default.
   Restore an explicit `default` as Default; do not turn an absent field into
   an explicit Default. Keep any other settings changed while using the older
   release. Do not restore an old complete row over the current settings.
3. If the recorded runtime is unavailable, repair or update the existing
   profile through the normal runtime catalog and confirm compatibility.
   Runtime management is owner-only; if you lack access, ask the Studio owner
   to repair, update, or install the profile.
   A fresh installation can create a new profile ID. If the old profile cannot
   be recovered, compare the recorded distribution, build, accelerator and
   device requirements and explicitly select a compatible replacement before
   saving; record its new ID. Do not force an unavailable runtime, bypass
   qualification, or load the model using Default as a substitute. If a saved
   model was intentionally removed, do not recreate its settings without
   checking with the account owner.
4. While signed in to each affected account, fetch its read-only endpoint again
   and verify every restored `llama_runtime_id` matches that account's recorded
   value (or the explicitly approved replacement ID). Verify the saved GPU
   identities, index kind and tensor-split ratios where applicable, and confirm
   that quantizations left in the original shared set retain their settings.
   The installation owner may re-enable auto-switching only if it was enabled
   before the downgrade and only after all affected accounts have confirmed
   valid selections.

This procedure restores preferences, not runtime binaries, caches, or model
weights. It does not enable a feature that is disabled in the newer release.
It does not require direct database edits or replacing the account's database,
which could undo unrelated changes made during the downgrade.
