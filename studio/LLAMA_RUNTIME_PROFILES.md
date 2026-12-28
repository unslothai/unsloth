# Downgrading Studio with saved llama.cpp runtime profiles

Runtime profiles are remembered per model (including its GGUF variant) and account.
A release from before runtime profiles cannot honor a named profile. If that
release saves other settings for the same model, it may replace the saved row
and discard the runtime choice. Reinstalling the newer release cannot recover
a choice that the older release discarded.

Use a separate Studio data directory for the older release if possible. Do not
point two running Studio backends at the same writable data directory.

## Before downgrading

1. Note whether model auto-switching is enabled, then turn it off and stop model
   work. Do not use a model that requires a named runtime on a release that does
   not support it.
2. In the newer release, sign in to each account whose settings you want to
   retain. For each affected GGUF model, record the exact model and quantization,
   runtime label, catalog distribution and build or revision, accelerator
   (such as Vulkan or ROCm), selected GPU identities, GPU index kind, and any custom
   tensor-split ratios. Keep the record outside
   Studio's data directory.
3. Use the authenticated, read-only Studio endpoint
   `GET /api/settings/openai-auto-switch/overrides` in the newer release.
   The response's `overrides` object maps model identifiers to saved rows.
   Record each exact key that has a `llama_runtime_id` and its value, including
   explicit `default`. A missing field is not an explicit Default selection;
   the "Saved runtime or Default" selector placeholder cannot tell them apart.
   Keep this record private; model identifiers can include local filesystem
   paths. Do not copy authentication headers or tokens into the backup.
4. Shut down Studio before switching versions. Avoid saving model settings in
   the older release if you intend to reuse the same data directory.

## After returning to the newer release

1. Keep auto-switching off while restoring settings. Confirm you are signed
   into the same account. Use the same model and GGUF variant for each recorded
   preference; do not apply a preference to a different quantization by name.
   This procedure requires a release where named runtime profiles are enabled.
   If the feature is gated off, wait until it becomes available.
2. For eligible GGUF models, open Run Settings with the inference engine set to
   Auto. Compare the saved value from the read-only endpoint with the record.
   If it already matches, leave it alone. Otherwise select the recorded runtime
   in the llama.cpp runtime selector. Runtime reselection may prompt to reset
   GPU IDs, index kind and tensor split. Revalidate the recorded placement for
   the selected runtime; restore compatible GPU identities, index kind and
   custom tensor-split ratios before saving the
   current Run Settings. Restore an explicit `default` as Default; do not turn
   an absent field into an explicit Default. Keep any other settings changed
   while using the older release. Do not restore an old complete row over the
   current settings.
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
4. Fetch the read-only endpoint again and verify every restored
   `llama_runtime_id` matches the recorded value (or the explicitly approved
   replacement ID). Verify the saved GPU identities, index kind and tensor-split
   ratios where applicable. Re-enable auto-switching
   only if you previously used it and only after the affected models have
   valid selections.

This procedure restores preferences, not runtime binaries, caches, or model
weights. It does not enable a feature that is disabled in the newer release.
It does not require direct database edits or replacing the account's database,
which could undo unrelated changes made during the downgrade.
