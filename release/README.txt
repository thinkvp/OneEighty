OneEighty Motion Blur {VERSION}
==============================

Adds the motion blur of a 180-degree shutter to high-frame-rate footage
(50p, 59.94p) played at normal speed on a lower-rate timeline (25p), and evens
out the stutter of uneven conversions like 59.94p -> 25p.

https://github.com/thinkvp/OneEighty


REQUIREMENTS
  - Adobe Premiere Pro (tested with Premiere Pro 2026 / 26.x)
  - Windows 10 or 11 (64-bit). Recommended: NVIDIA GeForce RTX 20-series or
    newer with a current driver (the effect falls back to the CPU otherwise -
    correct, but much slower). The Microsoft Visual C++ runtime comes with
    Premiere Pro.
  - macOS: on hold. The last macOS build is v0.11.0 (macOS 12 or later on
    Apple Silicon), a separate download:
    https://github.com/thinkvp/OneEighty/releases/tag/v0.11.0


INSTALL ON WINDOWS
  Installer: run OneEighty-v...-setup.exe (uninstall from Windows Settings >
  Apps). Or, from the zip:
  1. Close Premiere Pro, After Effects and Media Encoder.
  2. Double-click "Install OneEighty.bat" and allow it to make changes.
  3. Start Premiere Pro: Effects > Video Effects > OneEighty >
     OneEighty Motion Blur.
  To remove a zip install, run "Uninstall OneEighty.bat".


INSTALL ON macOS (v0.11.0, the last macOS build: see REQUIREMENTS)
  The plugin isn't notarized by Apple, so macOS blocks it until you clear the
  "downloaded from the internet" flag. Close Premiere Pro, After Effects and
  Media Encoder, open Terminal and run these two lines (the second asks for
  your Mac password). This assumes the zip was unpacked in Downloads:

    xattr -dr com.apple.quarantine ~/Downloads/OneEighty-v0.11.0-mac/OneEighty.plugin
    sudo cp -R ~/Downloads/OneEighty-v0.11.0-mac/OneEighty.plugin "/Library/Application Support/Adobe/Common/Plug-ins/7.0/MediaCore/"

  Then in Premiere Pro: Effects > Video Effects > OneEighty > OneEighty
  Motion Blur. To update, delete the old OneEighty.plugin first (below).
  To remove it:

    sudo rm -rf "/Library/Application Support/Adobe/Common/Plug-ins/7.0/MediaCore/OneEighty.plugin"


USING IT
  Drop the effect on a 50p / 59.94p clip in a 25p sequence (clip at 100%).
  Sped-up clips work too, e.g. a slow-motion (S&Q) 25p file at 200%.

  Shutter angle       Amount of blur to simulate (180 = normal film look).
                      The slider starts at 90: below that the footage
                      already has the blur, so nothing changes.
  Quality             Normal: optical-flow motion blur, on the GPU.
                      High (default): in-between frames from the RIFE
                      neural network, averaged like a real shutter: clean
                      backgrounds next to fast objects. Needs the NVIDIA GPU
                      on Windows (otherwise renders as Normal). On NVIDIA
                      RTX 30-series and newer cards it runs through NVIDIA
                      TensorRT for RTX when this package includes it (the
                      "tensorrt-rtx" folder: NVIDIA's software under
                      NVIDIA's licence, see the notice in that folder);
                      elsewhere through its standard engine, which is about
                      3x slower than Normal. Advanced has its sample count
                      and analysis size for trading quality against speed.
  Exact frame timing  On (default): even motion for 59.94p -> 25p.
  Advanced            Fast playback (on by default: while Premiere plays,
                      a quicker, slightly less accurate blur; paused
                      frames, rendered previews and exports always use
                      Quality as set), source shutter angle / frame rate,
                      High samples, analysis size, how many samples share a
                      network pass and which engine runs it (TensorRT if
                      available, or Standard), motion-vector view,
                      Force CPU, debug log (Windows: %TEMP%\OneEighty.log,
                      macOS: ~/Library/Logs/OneEighty.log), updates.


UPDATES
  About once a day the effect asks GitHub whether a newer release exists (one
  anonymous request to the public releases page; nothing about you or your
  machine is sent). If there is one, the Advanced group and the Updates button
  say so. "Check for updates" checks now and offers to open the download page.
  To switch the automatic check off (studios / IT): set the environment
  variable ONEEIGHTY_DISABLE_UPDATE_CHECK=1, or
  - Windows: the DWORD registry value DisableUpdateCheck=1 under
    HKEY_CURRENT_USER or HKEY_LOCAL_MACHINE\Software\thinkvp\OneEighty
  - macOS: defaults write com.thinkvp.OneEighty DisableUpdateCheck -bool true
    (or the same key in a managed profile)


TIPS
  - Previewing is not real time: render the work area (Sequence > Render
    In to Out).
  - Long-GOP camera files (H.264 / HEVC, especially 10-bit 4:2:2) are slow
    for Premiere to decode. ProRes proxies make OneEighty roughly 4-5x faster
    to preview.
  - For 10-bit, log or graded footage, tick "Render at Maximum Depth" when
    exporting so the effect works in 32-bit float.


LICENCE
  MIT - see LICENSE.txt. Third-party components: see THIRD_PARTY_NOTICES.md.
