using System;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using LibreHardwareMonitor.Hardware;

class CpuReader {
    static readonly string Folder = AppDomain.CurrentDomain.BaseDirectory;
    static readonly string Stop = Path.Combine(Folder, "stop.flag");

    static void Report(string stage, Exception ex) {
        try {
            // Bounded diagnostics. Never log machine names or exception messages.
            File.WriteAllText(Path.Combine(Folder, "reader-status.txt"),
                DateTime.UtcNow.ToString("o") + " " + stage + " " + ex.GetType().Name);
        } catch (Exception) { }
    }

    static bool DesktopRunning() {
        var processes = Process.GetProcessesByName("unsloth-studio");
        try { return processes.Length != 0; }
        finally { foreach (var process in processes) process.Dispose(); }
    }

    internal static double Combine(double previous, double value, bool hottest) {
        return hottest ? Math.Max(previous, value) : previous + value;
    }

    static bool reportedPackage;

    static void Sample(IHardware[] packages, MemoryMappedViewAccessor view) {
        double temp = double.NegativeInfinity, watts = 0;
        foreach (var cpu in packages) {
            try { cpu.Update(); }
            catch (Exception ex) {
                if (packages.Length == 1) throw;
                watts = double.NaN;
                if (!reportedPackage) Report("package", ex);
                reportedPackage = true;
                continue;
            }
            double heat = double.NaN, draw = double.NaN;
            foreach (var sensor in cpu.Sensors) {
                if (!sensor.Value.HasValue) continue;
                double n = sensor.Value.Value;
                if (sensor.SensorType == SensorType.Temperature && n > 0 && n < 130 &&
                    (sensor.Name.Contains("Tctl/Tdie") || sensor.Name == "CPU Package" ||
                     sensor.Name == "Core (Tdie)")) {
                    heat = double.IsNaN(heat) ? n : Math.Max(heat, n);
                }
                if (sensor.SensorType != SensorType.Power || !(n >= 0 && n < 10000)) continue;
                if (sensor.Name == "Package" || sensor.Name == "CPU Package") draw = n;
            }
            if (!double.IsNaN(heat)) temp = Combine(temp, heat, true);
            watts = Combine(watts, draw, false);
        }
        if (double.IsInfinity(temp)) temp = double.NaN;
        if (double.IsNaN(temp) && double.IsNaN(watts)) throw new InvalidOperationException();
        view.Write(0, 0L);
        Thread.MemoryBarrier();
        view.Write(8, temp);
        view.Write(16, watts);
        // Preserve the V4 layout for previous clients. No power limits are collected.
        view.Write(24, double.NaN);
        view.Write(32, double.NaN);
        view.Write(40, packages.Length);
        view.Write(44, 0);
        Thread.MemoryBarrier();
        view.Write(0, DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
    }

    static void Run(MemoryMappedViewAccessor view) {
        var clock = Stopwatch.StartNew();
        long lastSeen = 0, nextCheck = 0;
        int failures = 0;
        Computer pc = null;
        IHardware[] packages = null;
        try {
            while (!File.Exists(Stop)) {
                if (clock.ElapsedMilliseconds >= nextCheck) {
                    if (DesktopRunning()) lastSeen = clock.ElapsedMilliseconds;
                    else if (clock.ElapsedMilliseconds - lastSeen >= 90000) return;
                    nextCheck = clock.ElapsedMilliseconds + 10000;
                }
                try {
                    if (pc == null) {
                        pc = new Computer { IsCpuEnabled = true };
                        pc.Open();
                        packages = pc.Hardware.Where(c => c.HardwareType == HardwareType.Cpu).ToArray();
                        if (packages.Length == 0) throw new InvalidOperationException();
                    }
                    Sample(packages, view);
                    failures = 0;
                } catch (Exception ex) {
                    view.Write(0, 0L);
                    if (failures == 0) Report("sample", ex);
                    failures = Math.Min(4, failures + 1);
                    if (pc != null) {
                        try { pc.Close(); } catch (Exception close) { Report("close", close); }
                        pc = null;
                    }
                }
                int seconds = failures == 0 ? 2 : Math.Min(30, 2 << failures);
                for (int i = 0; i < seconds && !File.Exists(Stop); i++) Thread.Sleep(1000);
            }
        } finally {
            view.Write(0, 0L);
            if (pc != null) pc.Close();
        }
    }

    static void Main() {
        try {
            using (var map = MemoryMappedFile.CreateNew(@"Local\UnslothLhmCpuV4", 48))
            using (var view = map.CreateViewAccessor()) Run(view);
        } catch (Exception ex) {
            Report("reader", ex);
            Environment.ExitCode = 1;
        }
    }
}
