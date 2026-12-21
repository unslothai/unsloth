# Optional Windows CPU telemetry for Studio

Enable Temperature and Power in the detailed Live monitor. Windows firmware zones cannot reliably identify the CPU. This optional source-only example reads all CPU packages via LibreHardwareMonitor 0.9.6 (MPL-2.0). No driver or binary is bundled. Studio never starts the reader or requests elevation.

Obtain LibreHardwareMonitor.zip from the official v0.9.6 release (SHA256 086d9f1b5a99e643edc2cfaaac16051685b551e4c5ac0b32a57c58c0e529c001). From the unpacked release folder in PowerShell, with $repo pointing to the fork, run

    $dest = "$HOME\.unsloth\studio\cpu-reader"
    New-Item -ItemType Directory -Force $dest
    Copy-Item *.dll $dest
    Copy-Item LibreHardwareMonitor.exe.config "$dest\CpuReader.exe.config"
    & C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe /nologo /target:winexe "/out:$dest\CpuReader.exe" "/reference:$dest\LibreHardwareMonitorLib.dll" "$repo\tools\live-cpu\CpuReader.cs"

Start Studio, then manually run CpuReader.exe from the destination directory. Hardware access may require administrator privileges for the reader alone. Review the source and verify the dependencies before running. The reader exits after Desktop has been absent for about 90 seconds or when stop.flag exists alongside the executable.

Live monitor displays package watts as text. Detailed Monitor graphs power and estimates Wh from consecutive raw readings in the selected window. Missing data, pauses and gaps over 15 seconds break integration. No model database or power limits are required.

The V4 reader samples every two seconds and reports the hottest package and total watts when all packages report power. Older limit fields are reserved and ignored. The backend accepts legacy V3 and V4 data and rejects readings older than eight seconds. Treat local readings as informational.

Run python tools/live-cpu/test_cpu.py to test sample handling without Windows hardware.

For an isolated Windows test of aggregation, missing sensors and rediscovery, run from tools/live-cpu with the .NET Framework compiler on PATH. The test substitutes hardware fixtures and uses anonymous memory.

    csc /main:ReaderTest /out:ReaderTest.exe CpuReader.cs ReaderTest.cs
    .\ReaderTest.exe

CPU and GPU energy use the same selected window. Integration clips valid segments at the left edge, uses package sample age when available and excludes pauses. Chart reduction retains observed power and temperature extrema separately from the Wh calculation. With multiple packages, a failed package update suppresses aggregate watts while working packages still report temperature.

The optional sampled_at_ms field identifies each hardware measurement. A stable offset maps it onto the chart clock. Duplicate and out-of-order observations add no energy. Missing temperature and power readings break only the affected series. GPU identifiers are collected across the full selected window.
