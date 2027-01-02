Unsloth portable build
======================

Everything Unsloth needs is in this folder. Nothing is installed and nothing is downloaded at the
first start, so it also works on a computer without internet.

Needs
  Windows   10 or 11, x64
  Linux     x64, Ubuntu 22.04 or as new (glibc 2.35), and a desktop for the window
  macOS     15 or newer, Apple Silicon
  On Windows the window uses Microsoft Edge WebView2, which is a part of Windows 11 and of current
  Windows 10. Without it, Unsloth opens in your browser instead.
  The "cuda" archives are for NVIDIA cards from the GTX 16 and RTX 20 series on, with driver 580 or
  newer. The "vulkan" archives run on NVIDIA, AMD and Intel cards, and without a card on the CPU.

Start
  Windows   double-click Unsloth.exe. Unpack to a short path, such as C:\Unsloth
  Linux     ./unsloth
  macOS     copy this folder out of the disk image, then double-click Unsloth

Models
  Download one from the model picker, or without internet add the folder that holds your .gguf files
  there.

Your files
  Chats, settings, downloaded models and caches are in the "data" folder. Move or copy this whole
  folder to move Unsloth to another disk or computer. To remove Unsloth, delete it.

Update
  Settings > About > Update, or in a terminal:
    unsloth studio update                      newest version from GitHub
    unsloth studio update --from <archive>     from an archive you downloaded, without internet
    unsloth studio update --rollback           back to the version before the last update
  If a new version does not start, its window offers to go back to the one before it.
  On Windows and Linux you can also unpack a newer archive over this folder. "data" is not in the
  archive and is kept. Not on macOS, where Finder would replace the whole folder with your chats.

Repair
  If files are missing, unpack the archive of the same version over this folder. On macOS, quit
  Unsloth and replace only the "app" folder with the one in the disk image.

Terminal
  "unsloth" in these commands is unsloth-cli.bat on Windows and ./unsloth on Linux and macOS. For a
  server without a window:
    unsloth studio

Unsloth is licensed under AGPL-3.0 and Apache-2.0: https://github.com/unslothai/unsloth
