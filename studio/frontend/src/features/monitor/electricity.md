# Energy and electricity estimates

As the server owner, open Settings → System → Electricity cost. Choose a meter, enter prices, enable tracking and save. On the Monitor page choose Session, Latest generation, Today, This month or All time. The floating panel shows session readings in Detailed view. Clicking its heading opens settings.

## Where measurements run

The Studio backend normally updates the meter every three seconds. After two quiet intervals with continuous sensor history, it can wait up to six seconds between checkpoints. The hardware readers keep their normal cadence. Starting a request cancels the extra wait. If a request starts within the first three seconds, the next reading stays on schedule. Otherwise the writer wakes immediately. Without buffered readings or API Monitor logging, the normal interval applies.

You can close all browser tabs or leave the dashboard. Closing Desktop to the tray may keep its backend running. Stopping the backend stops the meter. Disable tracking and save to pause it deliberately.

A session lasts for the lifetime of the backend. Reopening a window or opening another tab shows the same session. The owner's meter measures the entire host, including other applications and idle consumption. A shared server uses one meter and one tariff schedule. Other accounts retain access to their own earlier readings and archives. Their saved settings cannot start a second meter.

## Monitor history and Usage

Record history and electricity tracking can be enabled independently. A recorded hardware sample is taken every ten seconds. CPU watts and temperature share the same package reading. Older records and missing sensors have unknown power. Averages and peaks are stored separately. Peaks in different series may have occurred at different times. Live watt-hours use the live observation window only. The meter never charges for a gap by replaying chart averages.

The chart recorder retries failed writes on its normal schedule, keeping the last ten minutes of failed batches in memory. An extended write failure or stopping with the store still unavailable can lose those samples. This does not change the separate electricity ledger. The two optional CPU power columns are added in place on first access to existing Monitor history. Earlier readers use named columns and ignore them. Clearing the recorded charts does not delete the electricity ledger or the Usage report.

Usage estimates token charges from provider prices and may include approximate token counts. A zero provider price for a local model says nothing about the electricity used by the computer. These estimates never replace measured hardware samples or confirmed generation counts in the electricity meter.

## Shared servers

Enable the owner's meter and API Monitor logging. On the Monitor page, open **User activity** to see output tokens and active request time by user. Only the signed-in owner sees this table. It opens on All time, covering the current ledger across backend sessions. Choose Today, This month or a custom range of inclusive calendar dates in the meter's time zone. This selection is independent of the energy card. For a custom range, apply both dates before exporting.

**Export CSV** downloads the visible activity totals as UTF-8. Each row contains a username or the combined deleted-users label, output tokens and active seconds. The file contains no energy, prices or account IDs. Check any incomplete-data warning in the table before using the numbers. Treat the export as private.

The model selector filters inference statistics. It does not divide shared CPU and GPU readings among models. Switching models while paused keeps the hardware history. Changing accounts clears both the selection and the readings.

Media and embedding requests count toward user activity time without adding text tokens. A final token count of zero overrides the running counter. If a stream ends before its final count arrives, the last confirmed counter may be shown as an incomplete total. When only the last choice of a multi-output request is known, it is also incomplete. Neither case contributes to a price per 1,000 tokens. Stream chunks are never counted as tokens.

The output tokens on the main card still refer to the owner's own requests. Energy and charges stay with the host.

The server counts the time during which a user has at least one active request. If Alice makes two overlapping requests lasting from 0 to 4 seconds and from 2 to 5 seconds, she records 5 active seconds and the output tokens of both requests. If Bob also makes a request from 2 to 5 seconds, he records 3 seconds. Consequently the sum of all users' times can exceed the elapsed time. Active time is split at midnight in the meter's time zone. Output tokens are counted on the completion date.

Disabled logging, missing token counts, a disconnected cursor or overflow of the 4,096-completion host buffer can leave gaps. The table warns when totals may be incomplete and keeps known values visible. Older days with only cost allocations keep their original meter totals and are flagged as incomplete. There is no conversion of past charges to request durations. Hardware coverage and tariff gaps are reported separately.

The server stores daily activity totals by account ID, without prompts, responses or request IDs. It resolves current names when displaying results, so renaming a user preserves their history. Deleted accounts appear under one label. A new account that reuses a name starts with a new ID and cannot access the former account's records.

## Persistence

The owner can read a filtered report from `GET /api/energy/usage` with `period=today|month|all|custom`. Custom ranges take `first` and `last` in YYYY-MM-DD format. The UI supplies the current settings revision as `expected` to detect conflicting edits. A change of login cancels the read. The live snapshot already contains the all-time table.

The browser reads authenticated snapshots from `GET /api/energy`. These include current power, the active rate, dates in the meter’s time zone, a limited history for the current day and totals for each selectable period. A hidden tab stops refreshing its view. Showing it refreshes the snapshot. Disabling tracking slows display updates. These refreshes never advance the meter.

The server keeps settings and daily totals in `energy/electricity.sqlite3` under the Studio data directory. One process owns the writer lock. If the database is busy, the sampler waits once per poll across accounts and keeps collecting in memory. It retries pending writes on the next poll. The dashboard warns when a write fails. A longer outage puts more unsaved readings at risk.

Each successful checkpoint saves settled readings and a small recovery summary for any interval still waiting on sensors. After a crash, the meter marks the unconfirmed duration as missing and preserves known output tokens without assigning a price. It does not charge for time while the backend was stopped. Readings since the last successful checkpoint can be lost. In healthy conditions that window is normally around three seconds under load or up to six when idle. Scheduling delays, a stalled sensor or a failed write can extend it. The recovery summary contains no request IDs, prompts or responses.

On orderly shutdown the service waits up to about 2.4 seconds for a fresh hardware reading and interpolates back to the shutdown boundary. The waiting period is excluded. Without a bracketing measurement the uncovered interval is reported as missing.

## Schedule

Use one, two or three tariff zones as a starting template, or add more with + Zone. Each zone can have multiple intervals. A blank rate means unpriced energy. Zero means free electricity. The example schedules may differ from your utility’s tariffs.

Timeline accepts digits such as 0700 and inserts the separator. Edit start times in ascending order from midnight. Each interval ends at the next start. Use Split to create an extra interval. By zone accepts unordered ranges separated by semicolons or newlines. For example, enter `7.00-10.00; 17.00-21.00` for one zone and `23:00-07:00` for an overnight zone. Assign every minute once. The editor identifies the first gap or overlap and requires every zone to be used. Minute resolution allows up to 1,440 intervals.

The first setup or Desktop import sends the browser’s time zone. Later devices use the saved zone shown above the schedule. Prices affect future readings. Historical charges retain their original price. On the current backend a change of currency archives the previous ledger before starting an empty one. Enter the new prices when changing currency. No exchange rate is applied. Changing the accounting time zone archives any existing days, including free and unpriced days, to preserve their original dates and activity totals.

Settings and date-range deletions carry the revision seen by the editor. After another window writes a change, reload the latest revision or review your edits before saving them against that revision. Delete statistics removes an inclusive range of dates or the entire current ledger after confirmation. It leaves prices and archives unchanged. Keeping tracking enabled starts a new reading after deletion.

## Archives

Open the archives section under Electricity cost. Select a ledger and optionally set both date bounds. The table loads 100 days per page, newest first. Open **User activity** on a recorded day to see its per-user totals as the owner. Export CSV covers the full selected range and includes daily totals, CPU and GPU kWh, prices, output tokens, unpriced energy and missing seconds. This archive export omits account names and the per-user activity table. The separate activity CSV is available for the current ledger only. Each archive has its own revision. A concurrent change invalidates a stale deletion or export.

The daily list and CSV request only totals. Opening a day's activity loads names and usage for that day alone. Names refresh while the day is open. Closing it cancels any pending activity request. An older server may still send the full report, in which case Studio discards the activity rows from the daily list and export.

An unreadable summary is marked unavailable. An archive with a damaged day still shows its readable dates. If only recovery or session metadata is damaged, the archive shows the verified daily totals with a warning. The CSV adds a `damaged` column and leaves unavailable measurements empty. Healthy exports keep the existing columns. If the archive's identifier, revision or source is invalid, the server logs a warning and omits that archive. The stored data remains in place. Keep a backup before attempting repairs.

Archive deletion permanently removes the selected days after confirmation. Export the range first if you need a copy of the daily meter totals. Old per-name SQLite records are registered in place on first startup. Deleting dates from those archives also removes those dates from the original rows.

## Hardware and coverage

Detailed Monitor integrates the visible graph window. The electricity card measures the period selected in the card, including time away from the page. A backend session and a graph window can start at different times.

After a missed CPU read, a matching sensor history can restore measured points on the graph. Gaps without evidence of coverage remain visible. A continuous driver history can also cover a missing instantaneous GPU reading. Where a GPU UUID is available, a change starts a new series even if the replacement has the same model and index.

On Windows the optional LibreHardwareMonitor bridge provides timestamped CPU temperature and package power through an existing local V3 or V4 mapping. Readings older than eight seconds expire. Where only temperature is available, choose GPU for electricity estimates. CPU watts are measured package power. They do not represent a thermal rating or a power limit.

## Reading meter health

The owner can expand the energy card to inspect the active meter. The saved time is the server timestamp recorded for the last successful SQLite transaction. A failed write raises a warning immediately. While the meter is enabled, 15 seconds without a successful write also triggers a warning. A disconnected browser cannot diagnose the server from its last snapshot.

The day picker fetches missing intervals on demand for the selected date in the meter's time zone. The report distinguishes absent CPU, GPU or both readings, sampling pauses, clock discontinuities and recovery after an interrupted checkpoint. Durations count missing time only. Adjacent losses of the same kind are combined. Each day's totals retain the full duration even when only the latest 128 intervals are available. Earlier versions recorded totals without timestamps, so older gaps can have no details. An approximate time is indicated for clock adjustments. Interpolation can cover a short break between sensor samples. The day report flags it separately, even on a day with no unmeasured time. The flag is optional on older servers, which can still report today's estimates through the live totals.

Expand **Measurement quality** to compare the share of measured, interpolated and missing time for the meter and for each selected sensor. These percentages describe coverage, not sensor accuracy. A missing required reading makes that time missing for the meter. Otherwise overlapping CPU and GPU interpolation counts once. Each sensor uses only the time it was selected. If a request crosses midnight, its completion day can carry an estimated price even when all of that day's sensor readings were measured. The journal always uses the actual date of the affected measurements. Switching off tracking adds no missing time.

The interpolation journal distinguishes delayed samples from estimates based on interval endpoints. These are observable sampling conditions. They do not prove that a particular driver, server load or sleep state caused the interruption. The service keeps bounded details and separate cumulative durations. Older days are not backfilled. If measurement quality tracking starts partway through a day, the percentages cover only that part and the report labels them accordingly.

A priced period with interpolated readings shows **≈** before its cost. Actual gaps and unpriced intervals still prevent a full comparison price. The meter card marks a partial subtotal with an asterisk. Latest generation also marks its generation and per-1,000-token prices when estimated. For longer periods, interpolation during idle time does not imply interpolation during generation.

The comparisons use today so far against all of yesterday and this calendar month so far against the previous calendar month. They use the active ledger and exclude archives. An empty period has no baseline. A zero baseline, missing data, interpolation or incompatible meter configurations suppress percentage changes for affected values. Energy remains visible when prices are unavailable.

These fields are additive. Older versions can discard diagnostics when rewriting a day. Keep a database backup before a downgrade. Never replace a live database with an earlier copy to roll back the application.

## Measurement boundaries

- Estimated watts equal the sum of the selected sensor readings and other watts, divided by PSU efficiency as a fraction. At 100% efficiency with zero additional watts, the estimate uses raw sensor power. Hourly cost uses the current rate.
- GPU is the default. CPU and combined modes require CPU package power. No hardware drivers are installed. GPU totals require readings from each visible GPU. Avoid combined mode on devices with shared package power.
- With a single supported CUDA GPU, the meter can integrate driver power samples between polls. If adjacent samples are more than 500 ms apart, it interpolates just the gap and preserves the surrounding samples. The dashboard marks affected graph windows with ≈ and the electricity card warns when the selected estimate uses such a gap. With multiple GPUs or no usable driver history, estimates use poll endpoints and can miss short bursts. Driver counters and instantaneous readings can disagree during transitions. Compare dashboard and meter totals over the same time window after both have settled.
- CPU package and GPU readings have their own timelines. A repeated package timestamp can delay settlement. Interpolation over a missing package publication (more than three seconds between buffered readings) or a stalled GPU trace marks the affected estimates as approximate. Combined readings end at the earlier measured boundary and the next sample can settle the remainder. After a failed CPU read the backend allows one more poll for recovery. It accepts a matching previous reading followed by continuous package history through the failed poll with at most three seconds between readings. Otherwise it reports a gap. Clock discontinuities and gaps over 15 seconds also prevent reliable integration. A deliberate pause does not add a measurement gap.
- Latest generation waits for the first measured portion of a new request group before showing its cost. A request can finish before the next sensor update. During this wait the previous group's price is hidden.
- Generation covers the union of observed request windows, including queuing and prefill. Latest generation shows the newest continuous group. API Monitor logging is required for token coverage. The service consumes a per-account cursor over up to 1,024 recent completions independently of the 50 visible entries. A cursor reset or overflow marks the affected interval as incomplete. The running service retains up to 1,024 group summaries in memory so that late overlapping completions can invalidate a previously quoted price. This correction history ends at restart. A missing token count in an overlapping request can exclude the entire group from token pricing. The estimates include background and idle consumption.
- Request durations use the monotonic clock. For tariff changes and midnight, the meter also checks the calendar times observed at the request boundaries. If the clock crosses midnight backwards and a group finishes on an earlier day than one it touched, the meter retains its energy, cost and known tokens but excludes it from the per-token price. This keeps deleting a date from leaving a price for a removed request.
- Each request contributes output tokens on its completion date. A fully observed, priced group contributes generation cost and priced tokens when the group ends. Consequently the denominator for a day can include tokens completed on an earlier day. The price per 1,000 output tokens equals 1,000 times generation cost divided by priced tokens. Deleting a day excludes affected cross-midnight groups from token pricing. For older summaries without a group breakdown the meter may drop the affected price aggregate while retaining energy and token totals.

## Upgrade and rollback

Stop older Studio processes before upgrading. Back up the Studio data directory before a downgrade. The backend preserves existing SQLite day rows in place and starts a separate ledger using the saved settings for each account ID. Multiple former names stay in separate archives. The matching current name takes precedence when selecting settings. A downgrade cannot interpret the new per-ID ledgers and may restart old meters. Restore a consistent pre-upgrade backup before running an older server.

An uninitialized local Desktop backend can accept the signed-in owner's browser archive once. The client checks the owner-specific v2 archive and current-day update, falling back to v1 when needed. Old browser keys without an account ID are eligible only in single-user Desktop mode. Settings carry forward, and past daily totals appear separately in Archives. The client omits request cursors and in-flight identifiers. If import fails, the original records remain available for retry.

The browser backup is left unchanged for rollback. New server readings, price changes and deletions do not update that old copy. A downgrade to a browser-only release will see the older data. Preserve the Studio data directory across upgrades. Clearing browser data will remove the local backup but leaves server history intact.

An older backend that returns HTTP 404 or 405 on the initial probe uses browser collection. That mode needs a running client, secure storage and Web Locks. One tab samples the system and API Monitor and saves a daily update in local storage. Its authenticated request cursor can recover buffered completions. A server with only the original 50-entry monitor has limited token coverage. Once the client recognizes server accounting, connection failures and subsequent 404 responses show an error and never start a parallel browser sampler.

Browser collection scopes its keys and locks to the account ID when available. With a server too old to identify accounts it may use a login-specific key. Only the owner can start the browser sampler. An access denial never starts local tracking. Server archives and the owner's activity table require the updated backend.

## Recovery and report freshness

A failed daily read leaves the previous sample and event cursors available for retry. The meter publishes the affected days and per-user activity together. The host uses the same observed tariff and date boundaries across accounts, including when a completion arrives between a sensor reading and a poll of the request log. The selected GPU window uses the hardware timeline where available. A faster clock sync can move the displayed window without changing the duration of a measured burst.

When tracking starts, the writer creates a small file named `electricity.pending` beside its SQLite database. A clean shutdown removes it. If the last write still fails after a retry, Studio tries to save the affected daily rows in that file. On restart the writer checks the meter revision and the last committed sample before applying the rows once. A later edit or deletion takes precedence. Keep this file with the database and protect both as local usage data. Older versions do not replay pending rows. Let this version recover and shut down cleanly before rolling back.

A warning in Monitor means a previous session stopped unexpectedly and some measurements may be missing. A power cut, a full disk or a failed sensor can still leave gaps. An unreadable recovery file is set aside for diagnosis. If the dashboard loses a previously available driver history, it marks estimates with ≈. Cached GPU readings share one timestamp. CPU readings after an outage resume billing only where the sensor history proves coverage.

The owner and user reports share the same shutdown boundary. The meter uses elapsed time for durations and the meter calendar for tariff boundaries and the day of completion. Reports flag ambiguous days when a clock correction prevents a reliable split. The server caches up to four recent date ranges separately from account names.

If a clock correction crosses a tariff boundary twice between polls, request timestamps can establish the rate for a short generation. Where the exact transition is unknown, the meter estimates it between observations. Deletion uses an elapsed-time cutoff within the current session so a backward clock adjustment cannot discard new requests. A clock change on the viewing device alone does not change server billing.

Studio saves pending per-user corrections as daily token and time totals in the same checkpoint as the meter. If a completion arrived just after the sensor timestamp, reopening that checkpoint applies the correction once. Each active account's overlapping requests share elapsed time. The server uses monotonic timestamps when available and the local calendar for assigning totals to dates.

A gap in GPU history cannot be fixed by moving the boundary of a chat request. The meter retains the valid portions of each sensor curve. If an established history source temporarily falls back to endpoint readings, the meter marks those estimates until the history returns or the device changes.

An estimated energy total and an estimated generation price have separate indicators. Idle interpolation can mark the total while a measured reply keeps its regular price. Archive totals and individual days retain their estimate indicator, including in the daily CSV export. Historical records without detailed attribution retain their original energy amounts.

Server collection continues when no reports are open. After the initial check, a visible meter card or its settings panel requests fresh snapshots. Closing the last view stops those reads. The dashboard requests the account breakdown only while its section is expanded. Unchanged settings and archive summaries can be omitted from subsequent reads. A restart, account change, settings revision or archive deletion invalidates that snapshot. Older clients can still request full snapshots.

If the saved tariff is unreadable, tracking pauses. Check the currency, meter, prices and time ranges before saving replacement settings and enabling tracking. XXX identifies an unknown historical currency. You can still delete dates from your own history without replacing an unreadable tariff. A damaged session can reset the session display while verified daily totals and user activity remain available.

Only a missing endpoint on the initial check enables the older browser sampler. Temporary errors never switch billing to a second meter.

## Verification

The Python test `tests/test_energy_shared_windows.py` and the frontend test `tests/monitor-recovered-power.test.ts` read the same sensor windows from `studio/backend/tests/fixtures/energy_windows.json`. Run both when changing recovery or integration rules.

From `studio/frontend` run `node --test tests/monitor-energy-health.test.ts tests/monitor-electricity.test.ts tests/monitor-energy-collector.test.ts tests/monitor-energy-server.test.ts tests/monitor-live-history.test.ts tests/monitor-sensor-energy.test.ts`. These cover calculations, graph windows, the legacy sampler and the authenticated snapshot and migration contract using isolated storage and simulated responses.

After a frontend build, set `CHROMIUM` to a local Chrome or Edge executable. Run `node tests/electricity-layout.mjs` to check the editor with English and Russian labels at multiple scales. Run `node tests/electricity-dialog.mjs` to exercise the full settings dialog in both orientations, a real browser lock for the legacy sampler, member history, the owner table and archived activity. These fixtures use isolated profiles, simulated server responses and a simulated coarse pointer for the dialog. Set `SCREEN_DIR` to save dialog screenshots and the English and Russian activity cards.

From `studio/backend` run `python -m pytest tests/test_energy_gaps.py tests/test_energy_health.py tests/test_energy_math.py tests/test_energy_store.py tests/test_energy_service.py tests/test_energy_routes.py tests/test_api_monitor.py`. These cover delayed readings, independent clocks, time-zone changes, partial generation groups, writer exclusion, account isolation, restart and checkpoint recovery.

Run `python -m pytest tests/test_energy_accounts.py tests/test_energy_host.py tests/test_energy_archives.py tests/test_energy_sensor_boundaries.py tests/test_energy_math.py tests/test_energy_cadence.py tests/test_energy_routes.py tests/test_api_monitor_energy.py` for account lifecycle, overlapping requests, archives, hardware freshness and cursor regressions. Run `node --test tests/monitor-energy-archive.test.ts tests/monitor-energy-usage.test.ts` from the frontend for export and paging checks.
