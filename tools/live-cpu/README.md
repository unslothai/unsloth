# Optional Windows CPU telemetry for Studio

Enable Temperature and Power in the detailed Live monitor. Windows firmware zones cannot reliably identify the CPU. This optional source-only example reads all CPU packages via LibreHardwareMonitor 0.9.6 (MPL-2.0). No driver or binary is bundled. Studio never starts the reader or requests elevation.

Obtain LibreHardwareMonitor.zip from the official v0.9.6 release (SHA256 086d9f1b5a99e643edc2cfaaac16051685b551e4c5ac0b32a57c58c0e529c001). From the unpacked release folder in PowerShell, with $repo pointing to the fork, run

    $dest = "$HOME\.unsloth\studio\cpu-reader"
    New-Item -ItemType Directory -Force $dest
    Copy-Item *.dll $dest
    Copy-Item LibreHardwareMonitor.exe.config "$dest\CpuReader.exe.config"
    & C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe /nologo /target:winexe "/out:$dest\CpuReader.exe" "/reference:$dest\LibreHardwareMonitorLib.dll" "$repo\tools\live-cpu\CpuReader.cs"

Start Studio, then manually run CpuReader.exe from the destination directory. Hardware access may require administrator privileges for the reader alone. Review the source and verify the dependencies before running. The reader exits after Desktop has been absent for about 90 seconds or when stop.flag exists alongside the executable.

The optional V4 reader publishes a session-local snapshot every two seconds. Its 48 bytes are little-endian Unix milliseconds (int64), four doubles (hottest package °C, total package W, PPT limit W, nominal W), then two int32 values (package count and nominal type, 0 unknown, 1 TDP, 2 PBP). Missing values use NaN. Power totals require readings from every package. The consumer also accepts legacy V3 single-package snapshots. It opens existing mappings read-only and ignores future timestamps and samples older than eight seconds. Readings are informational, other local processes could spoof them.

After a sensor exception the reader invalidates the snapshot, retries hardware discovery after 4–30 seconds and records the last error class and time in reader-status.txt. Only explicit watt-valued PPT limits set the scale. Otherwise the display uses 150% of the nominal value for headroom. The tick marks the nominal value if in range. Without either reference the display shows watts alone.

An explicit TDP or Processor Base Power sensor takes precedence. For one package with measured power, exact model fallbacks are [Ryzen 9 5900X](https://www.amd.com/en/products/processors/desktops/ryzen/5000-series/amd-ryzen-9-5900x.html) (105 W TDP), [i7-10700](https://www.intel.com/content/www/us/en/products/sku/199316/intel-core-i710700-processor-16m-cache-up-to-4-80-ghz/specifications.html) (65 W TDP), [i5-12400](https://www.intel.com/content/www/us/en/products/sku/134586/intel-core-i512400-processor-18m-cache-up-to-4-40-ghz/specifications.html) (65 W PBP), [i7-13700K](https://www.intel.com/content/www/us/en/products/sku/230500/intel-core-i713700k-processor-30m-cache-up-to-5-40-ghz/specifications.html) and [i9-14900K](https://www.intel.com/content/www/us/en/products/sku/236773/intel-core-i9-processor-14900k-36m-cache-up-to-6-00-ghz/specifications.html) (125 W PBP). Suffixes matter. Neither rating implies a turbo limit.

Run python tools/live-cpu/test_cpu.py to test sample handling without Windows hardware.

For an isolated Windows test of aggregation, missing sensors and rediscovery, run from tools/live-cpu with the .NET Framework compiler on PATH. The test substitutes hardware fixtures and uses anonymous memory.

    csc /main:ReaderTest /out:ReaderTest.exe CpuReader.cs ReaderTest.cs
    .\ReaderTest.exe
