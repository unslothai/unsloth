using System;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using LibreHardwareMonitor.Hardware;
class CpuReader {
 static string folder=AppDomain.CurrentDomain.BaseDirectory;
 static void Main(){
  var pc=new Computer{IsCpuEnabled=true};
  try{
   using(var map=MemoryMappedFile.CreateNew(@"Local\UnslothLhmCpuV3",32))
   using(var view=map.CreateViewAccessor()){
    pc.Open();
    var cpu=pc.Hardware.First(c=>c.HardwareType==HardwareType.Cpu);
    cpu.Update();
    var temps=cpu.Sensors.Where(s=>s.SensorType==SensorType.Temperature).ToList();
    var pkg=temps.FirstOrDefault(s=>s.Name.Contains("Tctl/Tdie")||s.Name=="CPU Package"||s.Name=="Core (Tdie)");
    var power=cpu.Sensors.FirstOrDefault(s=>s.SensorType==SensorType.Power &&
        (s.Name=="Package" || s.Name=="CPU Package"));
    // A watt-valued limit only. PPT utilization and current draw are not limits.
    var ppt=cpu.Sensors.FirstOrDefault(s=>s.SensorType==SensorType.Power &&
        (s.Name=="PPT Limit" || s.Name=="CPU PPT Limit" || s.Name=="Package Power Tracking Limit"));
    if(pkg==null && power==null) return;
    int idle=0;
    while(idle<45 && !File.Exists(Path.Combine(folder,"stop.flag"))){
     idle=Process.GetProcessesByName("unsloth-studio").Length>0?0:idle+1;
     cpu.Update();
     view.Write(0,0L);
     view.Write(8,pkg==null ? double.NaN : (double)(pkg.Value ?? float.NaN));
     view.Write(16,power==null ? double.NaN : (double)(power.Value ?? float.NaN));
     view.Write(24,ppt==null ? double.NaN : (double)(ppt.Value ?? float.NaN));
     view.Write(0,DateTimeOffset.UtcNow.ToUnixTimeSeconds());
     Thread.Sleep(2000);
    }
   }
  }catch(Exception){Environment.ExitCode=1;}
  finally{pc.Close();}
 }
}
