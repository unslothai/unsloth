# Optional Windows CPU telemetry for Studio

Enable Temperature and Power in the detailed Live monitor. Windows firmware zones cannot reliably identify the CPU. This optional source-only example reads the first CPU package via LibreHardwareMonitor 0.9.6 (MPL-2.0). No driver or binary is bundled. Studio never starts the reader or requests elevation.

Obtain LibreHardwareMonitor.zip from the official v0.9.6 release (SHA256 086d9f1b5a99e643edc2cfaaac16051685b551e4c5ac0b32a57c58c0e529c001). From the unpacked release folder in PowerShell, with $repo pointing to the fork, run

    $dest = "$HOME\.unsloth\studio\cpu-reader"
    New-Item -ItemType Directory -Force $dest
    Copy-Item *.dll $dest
    Copy-Item LibreHardwareMonitor.exe.config "$dest\CpuReader.exe.config"
    & C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe /nologo /target:winexe "/out:$dest\CpuReader.exe" "/reference:$dest\LibreHardwareMonitorLib.dll" "$repo\tools\live-cpu\CpuReader.cs"

Start Studio, then manually run CpuReader.exe from the destination directory. Hardware access may require administrator privileges for the reader alone. Review the source and verify the dependencies before running. The reader exits after Desktop has been absent for about 90 seconds or when stop.flag exists alongside the executable.

The local session mapping contains a little-endian Unix timestamp (signed 64-bit seconds), degrees Celsius and watts (two doubles). Missing sensors use NaN. Samples older than eight seconds are ignored. These readings are informational and can be spoofed by other processes in the session. No power budget is estimated from TDP.

Run python tools/live-cpu/test_cpu.py to test sample handling without Windows hardware.
