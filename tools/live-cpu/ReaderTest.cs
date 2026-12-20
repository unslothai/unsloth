// Compile this file together with CpuReader.cs and /main:ReaderTest, without the LHM DLL.
using System;
using System.IO.MemoryMappedFiles;
using LibreHardwareMonitor.Hardware;

namespace LibreHardwareMonitor.Hardware {
    enum HardwareType { Cpu }
    enum SensorType { Power, Temperature }
    class Sensor {
        public string Name;
        public SensorType SensorType;
        public float? Value;
        public Sensor(string name, float? value, SensorType type = SensorType.Power) {
            Name = name; Value = value; SensorType = type;
        }
    }
    class IHardware {
        public HardwareType HardwareType { get { return HardwareType.Cpu; } }
        public Sensor[] Sensors;
        public bool Fail;
        public void Update() { if (Fail) throw new InvalidOperationException(); }
    }
    class Computer {
        public bool IsCpuEnabled;
        public IHardware[] Hardware { get { return new IHardware[0]; } }
        public void Open() {}
        public void Close() {}
    }
}

class ReaderTest {
    static void Check(bool success) {
        if (!success) throw new Exception("Unexpected package snapshot");
    }

    static void Sample(IHardware[] packages, MemoryMappedViewAccessor view) {
        var method = typeof(CpuReader).GetMethod("Sample",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static);
        method.Invoke(null, new object[] { packages, view });
    }

    static void Main() {
        var a = new IHardware { Sensors = new[] {
            new Sensor("CPU Package", 45, SensorType.Temperature),
            new Sensor("CPU Package", 60), new Sensor("CPU PPT Limit", 100),
            new Sensor("CPU TDP", 75), new Sensor("Processor Base Power", 65)
        }};
        var b = new IHardware { Sensors = new[] {
            new Sensor("Core (Tdie)", 53, SensorType.Temperature),
            new Sensor("Package", 40), new Sensor("PPT Limit", 90),
            new Sensor("Processor Base Power", 55)
        }};
        using (var map = MemoryMappedFile.CreateNew(null, 48))
        using (var view = map.CreateViewAccessor()) {
            Sample(new[] { a, b }, view);
            Check(view.ReadInt64(0) > 0 && view.ReadDouble(8) == 53);
            Check(view.ReadDouble(16) == 100 && double.IsNaN(view.ReadDouble(24)));
            Check(double.IsNaN(view.ReadDouble(32)) && view.ReadInt32(40) == 2 && view.ReadInt32(44) == 0);
            b.Fail = true;
            Sample(new[] { a, b }, view);
            Check(view.ReadDouble(8) == 45 && double.IsNaN(view.ReadDouble(16)));
            b.Fail = false;
            b.Sensors[1].Value = null;
            b.Sensors[2].Name = "PPT";
            b.Sensors[3].Name = "TDP";
            Sample(new[] { a, b }, view);
            Check(double.IsNaN(view.ReadDouble(16)) && double.IsNaN(view.ReadDouble(24)));
            Check(double.IsNaN(view.ReadDouble(32)));
            b.Sensors = new[] { new Sensor("Package", 42) };
            Sample(new[] { a, b }, view);
            Check(view.ReadDouble(16) == 102 && view.ReadDouble(8) == 45);
        }
        Console.WriteLine("Reader snapshot checks passed");
    }
}
