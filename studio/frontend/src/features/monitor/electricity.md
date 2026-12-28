# Energy and electricity estimates

Open Settings → System → Electricity cost. Choose a meter, enter prices, enable tracking and save. On the Monitor page choose Session, Latest generation, Today, This month or All time. The floating panel shows session readings in Detailed view. Clicking its heading opens settings.

## Where measurements run

The Studio backend samples the host about every three seconds while tracking is enabled. You can close all browser tabs or leave the dashboard. Closing Desktop to the tray may keep its backend running. Stopping the backend stops the meter. Disable tracking and save to pause it deliberately.

A session lasts for the lifetime of the backend. Reopening a window or opening another tab shows the same session. Signed-in accounts have separate settings, daily totals and request counts. Each meter measures the same host, including other applications. Adding several accounts’ estimates would count shared hardware more than once.

The browser reads authenticated snapshots from `GET /api/energy`. These include current power, the active rate, dates in the meter’s time zone, a limited history for the current day and totals for each selectable period. A hidden tab stops refreshing its view. Showing it refreshes the snapshot. Disabling tracking slows display updates. These refreshes never advance the meter.

The server keeps settings and daily totals in `energy/electricity.sqlite3` under the Studio data directory. One process owns the writer lock. If the database is busy, the sampler waits once per poll across accounts and keeps collecting in memory. It retries pending writes on the next poll. The dashboard warns when a write fails. A longer outage puts more unsaved readings at risk.

Each successful checkpoint saves settled readings and a small recovery summary for any interval still waiting on sensors. After a crash, the meter marks the unconfirmed duration as missing and preserves known output tokens without assigning a price. It does not charge for time while the backend was stopped. Readings since the last successful checkpoint can be lost. The recovery summary contains no request IDs, prompts or responses.

On orderly shutdown the service waits up to about 2.4 seconds for a fresh hardware reading and interpolates back to the shutdown boundary. The waiting period is excluded. Without a bracketing measurement the uncovered interval is reported as missing.

## Schedule

Use one, two or three tariff zones as a starting template, or add more with + Zone. Each zone can have multiple intervals. A blank rate means unpriced energy. Zero means free electricity. The example schedules may differ from your utility’s tariffs.

Timeline accepts digits such as 0700 and inserts the separator. Edit start times in ascending order from midnight. Each interval ends at the next start. Use Split to create an extra interval. By zone accepts unordered ranges separated by semicolons or newlines. For example, enter `7.00-10.00; 17.00-21.00` for one zone and `23:00-07:00` for an overnight zone. Assign every minute once. The editor identifies the first gap or overlap and requires every zone to be used. Minute resolution allows up to 1,440 intervals.

The first setup or Desktop import sends the browser’s time zone. Later devices use the saved zone shown above the schedule. Prices affect future readings. Historical charges retain their original price. Changing currency requires clearing priced history. Currency labels do not convert currencies.

Settings and date-range deletions carry the revision seen by the editor. After another window writes a change, reload the latest revision or review your edits before saving them against that revision. Delete statistics removes an inclusive range of meter dates or all history after confirmation. It leaves prices unchanged. Keeping tracking enabled starts a new reading after deletion.

## Hardware and coverage

Detailed Monitor integrates the visible graph window. The electricity card measures the period selected in the card, including time away from the page. A backend session and a graph window can start at different times.

On Windows the optional LibreHardwareMonitor bridge provides timestamped CPU temperature and package power through an existing local V3 or V4 mapping. Readings older than eight seconds expire. Where only temperature is available, choose GPU for electricity estimates. CPU watts are measured package power. They do not represent a thermal rating or a power limit.

## Measurement boundaries

- Estimated watts equal the sum of the selected sensor readings and other watts, divided by PSU efficiency as a fraction. At 100% efficiency with zero additional watts, the estimate uses raw sensor power. Hourly cost uses the current rate.
- GPU is the default. CPU and combined modes require CPU package power. No hardware drivers are installed. GPU totals require readings from each visible GPU. Avoid combined mode on devices with shared package power.
- With a single supported CUDA GPU, the meter can integrate driver power samples between polls. If adjacent samples are more than 500 ms apart, it interpolates just the gap and preserves the surrounding samples. The dashboard marks affected graph windows with ≈ and the electricity card warns when the selected estimate uses such a gap. With multiple GPUs or no usable driver history, estimates use poll endpoints and can miss short bursts. Driver counters and instantaneous readings can disagree during transitions. Compare dashboard and meter totals over the same time window after both have settled.
- CPU package and GPU readings have their own timelines. A repeated package timestamp can delay settlement. Combined readings end at the earlier measured boundary and the next sample can settle the remainder. After a failed CPU read the backend allows one more poll for recovery. It accepts a matching previous reading followed by continuous package history through the failed poll with at most three seconds between readings. Otherwise it reports a gap. Clock discontinuities and gaps over 15 seconds also prevent reliable integration. A deliberate pause does not add a measurement gap.
- Latest generation waits for the first measured portion of a new request group before showing its cost. A request can finish before the next sensor update. During this wait the previous group's price is hidden.
- Generation covers the union of observed request windows, including queuing and prefill. Latest generation shows the newest continuous group. API Monitor logging is required for token coverage. The service consumes a per-account cursor over up to 1,024 recent completions independently of the 50 visible entries. A cursor reset or overflow marks the affected interval as incomplete. The running service retains up to 1,024 group summaries in memory so that late overlapping completions can invalidate a previously quoted price. This correction history ends at restart. A missing token count in an overlapping request can exclude the entire group from token pricing. The estimates include background and idle consumption.
- Each request contributes output tokens on its completion date. A fully observed, priced group contributes generation cost and priced tokens when the group ends. Consequently the denominator for a day can include tokens completed on an earlier day. The price per 1,000 output tokens equals 1,000 times generation cost divided by priced tokens. Deleting a day excludes affected cross-midnight groups from token pricing. For older summaries without a group breakdown the meter may drop the affected price aggregate while retaining energy and token totals.

## Upgrade and rollback

Close older Studio windows before upgrading. On the first connection to an uninitialized local Desktop backend, the signed-in owner’s client can import the browser v2 archive and current-day update, falling back to v1 when needed. The server accepts the import only once. The client omits the request cursor and in-flight request identifiers. An unfinished generation is marked incomplete. Other accounts, remote servers and ordinary browser clients never receive an automatic import. If the import fails, the original records remain available and the client retries.

The browser backup is left unchanged for rollback. New server readings, price changes and deletions do not update that old copy. A downgrade to a browser-only release will see the older data. Preserve the Studio data directory across upgrades. Clearing browser data will remove the local backup but leaves server history intact.

An older backend that returns HTTP 404 or 405 on the initial probe uses browser collection. That mode needs a running client, secure storage and Web Locks. One tab samples the system and API Monitor and saves a daily update in local storage. Its authenticated request cursor can recover buffered completions. A server with only the original 50-entry monitor has limited token coverage. Once the client recognizes server accounting, connection failures and subsequent 404 responses show an error and never start a parallel browser sampler.

## Verification

From `studio/frontend` run `node --test tests/monitor-electricity.test.ts tests/monitor-energy-collector.test.ts tests/monitor-energy-server.test.ts tests/monitor-live-history.test.ts tests/monitor-sensor-energy.test.ts`. These cover calculations, graph windows, the legacy sampler and the authenticated snapshot and migration contract using isolated storage and simulated responses.

After a frontend build, set `CHROMIUM` to a local Chrome or Edge executable. Run `node tests/electricity-layout.mjs` to check the editor with English and Russian labels at multiple scales. Run `node tests/electricity-dialog.mjs` to exercise the full settings dialog in both orientations, a real browser lock for the legacy sampler and a server snapshot with a deliberately different browser clock. These fixtures use isolated profiles and a simulated coarse pointer for the dialog. Set `SCREEN_DIR` to save dialog screenshots.

From `studio/backend` run `python -m pytest tests/test_energy_math.py tests/test_energy_store.py tests/test_energy_service.py tests/test_energy_routes.py tests/test_api_monitor.py`. These cover delayed readings, independent clocks, time-zone changes, partial generation groups, writer exclusion, account isolation, restart and checkpoint recovery.
