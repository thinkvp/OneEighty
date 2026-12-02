# OneEighty Motion Blur: developer notes

Gives high-frame-rate footage (50p, 59.94p) on a lower-rate timeline (25p) the
motion blur a 180° shutter at the timeline rate would have recorded, and evens
out the uneven frame steps of non-integer conversions like 59.94p → 25p. Works
whenever Premiere would drop frames: clips at 100% speed, and slowed-down files
(e.g. S&Q 25p files holding 50p motion) sped back up.

## Effect controls

| Control | Meaning |
|---|---|
| **Shutter angle** | Look to simulate at the timeline rate (default 180°; 360° = maximum smear). Slider 90–360 (typed 0–720): at or below the footage's own exposure (source angle × timeline fps ÷ source frames per timeline second) `BlurHalfWidth` returns 0. |
| **Quality** | Default: **High** (since Dec 2026, chosen for Windows with the TensorRT engine, see *High engine*; without it High is several times slower than Normal). **Normal**: motion estimated with DIS optical flow at 960 px wide (MEDIUM preset), on the GPU with the blur (OpenCV DIS on the CPU when there's no GPU engine). **High**: the shutter integrated from RIFE in-between frames (6 by default, see below); falls back to Normal without a GPU engine, Vulkan or the model. Until v0.10 this was Normal (DIS FAST) / High (DIS MEDIUM) / Extra High (RIFE): with motion on the GPU, FAST saved ~4 ms per UHD frame for 0.4 dB, so it went. |
| **Exact frame timing** | On (default): each output frame is built at its exact timeline moment from the two source frames either side, so motion advances evenly (removes the 2/3-frame judder of 59.94p → 25p). Off: Premiere's own frame choice, blur only. No visible difference for 50p → 25p. |
| *Advanced* ▸ Fast playback | On (default): during playback and at reduced resolution (1/2, 1/4) the frame is built from Premiere's own frame and the neighbouring output frame the effect kept a copy of, with no extra source frames fetched (each fetch costs ~0.5 s on long-GOP footage). Less exact than the full path, so paused frames, rendered previews and exports never use it. Off: every frame takes the full path. Premiere only (see `PreviewFrame` in OneEighty.cpp). |
| *Advanced* ▸ High samples | RIFE in-between frames averaged per output frame, one network pass each (default 6; slider 2–16, typed up to 32). RIFE time scales with it; below ~4 a fast object's streak can break into steps. Quality High only. |
| *Advanced* ▸ High analysis size | Size RIFE works at: 540p · 720p · **1080p** (default) · 1440p, as a pixel budget (the frame is never scaled up). RIFE time scales roughly with pixel count; below 1080p cost 0.9–1.5 dB on the UHD tests (softer edges on fast motion). Quality High only. |
| *Advanced* ▸ High RIFE passes | How many samples share one network pass: Every sample · **Every 2nd sample** (default) · Every 3rd sample. Sharing samples take a pass run at their mean time and scale its motion to their own moment, so a High frame needs about 3–4 or 2–3 passes instead of 6. Premiere, UHD 32-bit float, RTX 5070 Ti, sustained: 5.6 frames/s (every sample) → 7.3 → 9.0; offline per frame 160–170 ms → ~120 ms → 78–101 ms. A moving outline is placed off by its speed × the time to the shared pass (~0.07 source frames for every 2nd, where the two samples err in opposite directions; ~0.14 for the outer samples of every 3rd). Side by side in Premiere on real footage (Dec 2026) neither could be told from every sample; every 2nd is the default for its margin. "Every sample" is the behaviour up to v0.11; clips saved before this control existed open on the default. CUDA engine only so far: on macOS every sample is still rendered. Quality High only. |
| *Advanced* ▸ High engine | What runs the RIFE network: Standard (ncnn on Vulkan, every platform) · **TensorRT if available** (default since Dec 2026). TensorRT runs the same network with NVIDIA TensorRT for RTX inside the GPU engine's own CUDA context (`rife/RifeTrt.cpp`, `ProcessShutter` in `gpu/GpuMotionBlur.cu`): the frames are reduced on the GPU and each sample is warped straight from the field on the device, so nothing is transferred and no Vulkan device or second CUDA context is involved. The model is rebuilt as ONNX layer by layer from the ncnn model the plugin ships anyway (`deps/make_rife_trt_models.py`; nothing else goes in), reworked to take the time as a number and return motion and mask, with its arithmetic in 16-bit; in 32-bit it reproduces the ncnn engine's High frames to 0.005-0.015 of 255 on average, in 16-bit to about 0.07, and side by side in Premiere it looked the same. (A 32-bit choice existed for a day: same look, more work, dropped.) Results can differ by one level in a few pixels from one start of the host to the next (TensorRT compiles the engine for the GPU at each start). Windows builds made with the TensorRT for RTX SDK under `deps\tensorrt-rtx` only: `build.bat` then prebuilds the engine with NVIDIA's tool and copies it and the runtime DLL (~230 MB) to `build\tensorrt-rtx`; the plugin links the runtime delay-loaded and works without it. Anything missing (macOS, a build or an install without it, a GPU it does not support: the prebuilt engine targets RTX 30-series and newer) or failing: the standard engine, for the same frame. The runtime is NVIDIA's, under NVIDIA's licence, not MIT: it stays out of this repository. `release/make_release.py` packages the folder (runtime, engine, the notice of NVIDIA's licence and NVIDIA's own open-source notices) into the Windows zip and installer whenever the build has it (`--no-tensorrt` leaves it out), and `THIRD_PARTY_NOTICES.md` carries the notice. That licence does not allow publishing performance figures, which is why this page gives none for it. Quality High only. |
| *Advanced* ▸ Source shutter angle | Shutter the footage was shot with (default 180°). |
| *Advanced* ▸ Source fps (0 = auto) | The clip's frame rate before any speed change; auto reads Premiere's original clip rate. |
| *Advanced* ▸ View | Result · Motion vectors (hue = direction, colour strength = speed, full at 1% of frame width per source frame; still areas grey). Shows why a shot artefacts. |
| *Advanced* ▸ Force CPU | Do everything on the CPU (troubleshooting). |
| *Advanced* ▸ Write debug log | One line per rendered frame in `%TEMP%\OneEighty.log`: path (`gpu` = motion and blur on the GPU, `rife` = Quality High, `hybrid` = CPU motion + GPU blur, `cpu`), frame formats, the frame rate / speed Premiere reports and source frames per output frame, timing plan and frame offset, how the fetched frames compare with Premiere's own, the fetch times, motion and total ms. |
| *Advanced* ▸ Updates [Check for updates] | Checks now and shows the result in a Windows message box (offers to open the release page if newer). When a newer release is known, the Advanced group and this button are renamed ("Advanced - update available", "Update vX available") via `PF_UpdateParamUI`. |

"Advanced" is a twirl-down group; Premiere ignores the start-collapsed flag, so
it shows open there. Parameter names are limited to 31 characters.

Saved projects identify controls by disk ID (`OneEightyParams.h`); retired IDs
are never reused. v0.8 replaced the Fast | Normal | High popup (ID 6) with
Normal | High (ID 15), so clips saved on Fast open on Normal. v0.10 kept ID 15
but changed its list from Normal | High | Extra High to Normal | High, without
migrating saved clips: a v0.9 clip on High (2) opens on the new High (RIFE).

**Update check** (`UpdateCheck.cpp`): about once a day, one anonymous GET of
`api.github.com/repos/thinkvp/OneEighty/releases/latest` on a background thread
(User-Agent `OneEighty-UpdateCheck/<version>`, nothing else sent); the result is
cached in `%LOCALAPPDATA%\OneEighty\update.txt`. Opt-out for studios / IT:
environment variable `ONEEIGHTY_DISABLE_UPDATE_CHECK=1`, or DWORD
`DisableUpdateCheck=1` under `HKCU` or `HKLM\Software\thinkvp\OneEighty` (the
button always works).

The GPU is used automatically when an NVIDIA GPU (RTX 20-series / Turing or
newer) and driver are present; otherwise everything runs on the CPU.

**Quality High** (`rife/`): for each output frame, 6 samples are spread evenly
over the shutter window around the output time; each sample is an in-between
frame from the RIFE v4.6 network (Practical-RIFE, MIT) between the two source
frames around its time (the frame before A / after B are fetched when the
window reaches them), and the samples are averaged. By default two
neighbouring samples share one network pass and scale its motion to their own
moment (*High RIFE passes* above). The network runs with ncnn
on the GPU through Vulkan (`RifeFlow.cpp`, which also carries RIFE's custom
Warp layer). It only supplies the motion and the blend mask (the network's own
last step is `mask × warp(frame0) + (1 − mask) × warp(frame1)`): the warping and
blending are done in CUDA on the original frames (`KRifeAccum`), so 10-bit /
log / 32-bit float footage keeps full precision and values above 1.0 pass
through (float and 8-bit renders agree to 102 dB; input ×1.5 → output max
1.500). RIFE sees an RGB copy clamped to 0..1, scaled to about 2.1 MP: a
whole-number reduction when one lands near the budget (UHD → exactly
1920 × 1080, `AnalysisSize` in `RifeFlow.cpp`), which OpenCV scales several
times faster than an odd ratio. All segments of an output frame go to RIFE in
one call, so each frame is scaled and handed to the GPU once.

## How it works

1. **Fetch.** The effect checks out its input at sub-frame times through the
   After Effects API, which Premiere honours: on a 25p timeline it can read the
   in-between 50p/59.94p source frames. (Premiere's GPU filter API cannot: it
   floors frame requests to whole timeline frames, so that route was dropped
   in v0.5.) On a speed-changed clip Premiere gives the effect times in the
   clip's own time, so frames are requested one source frame apart (clip
   rate), while the blur uses source frames per timeline second (clip rate ×
   speed).
2. **Timing.** Exact frame timing: output time p (in source frames) lies
   between frames A = floor(p) and B = A+1. Off: Premiere's frame and its
   neighbours one source interval away. On some speed-changed clip instances
   the computed A is one source frame away from the frame Premiere itself
   shows (measured: a 30p file at 200%, where it hid the frame of a ball's
   bounce). So on frames that sit exactly on a source frame the effect
   compares Premiere's frame with A, learns the offset (±1) per effect
   instance and shifts the plan; the debug log shows `offset` / `anchor`.
3. **Motion.** Dense optical flow A→B and B→A (or cur→prev/next) with DIS
   at 960 px wide: on the GPU (`gpu/DisFlowCuda.cuh`, `gpu/DisFlowMetal.inl`,
   see below), else OpenCV DIS on the CPU. DIS motion is smooth, so a fast object's
   motion spills 20–40 px past its outline and the blur would smear the
   background next to it (a court line beside a bouncing ball). Near motion
   boundaries each pixel therefore takes the colour-weighted median motion of
   nearby pixels (`RefineFlowEdges` in `MotionBlur.cpp`): background and line
   pixels side with the background around them, object pixels with the
   object. About +20 ms per UHD frame.
4. **Blur.** Each pixel is averaged along its motion path over the missing
   shutter time (long smears sampled from downscaled copies), A blurred at the
   output time and B likewise, blended by closeness. CUDA when available
   (`gpu/GpuMotionBlur.cu`), else OpenCV (`MotionBlur.cpp`).

**Shot changes inside a clip** (footage edited before it reached the timeline,
a nested sequence): with exact timing, A and B either side of a cut were
blended into a double exposure (59.94p → 25p), and Quality High morphed one
shot into the other (50p too). `FindCuts` (`MotionBlur.cpp`) compares the
sampled difference A–B with the differences next to it (P–A, B–N): a cut
stands at least 4× above them (and above 8 of 255); a fast pan or a flash
raises its neighbours too. Then the nearer frame is rendered alone, blurred
along the motion of its own shot, and a frame before A / after B that belongs
to another shot is left out of the motion. The debug log marks such frames
(`cut between A and B`, `cut before A`, `cut after B`). Checked on test clips
with a hard cut (`oe_gpu_offline`, `OE_CUTS=0` for the old behaviour), not yet
on real edited footage.

**Bit depth.** The effect declares 32-bit float BGRA to Premiere (preferred),
then 8-bit BGRA, so it shows Premiere's 32-bit badge and doesn't force a clip
into an 8-bit pipeline: no 8-bit banding on log/graded footage, and HDR values
above 1.0 pass through unclipped. In float the GPU path copies frames straight
into its float buffers; the CPU maths runs in float too. Motion is always
estimated on an 8-bit greyscale copy. Float and 8-bit renders of the same frame
agree to about 60 dB (`../prototype/validate_float.py`).

Premiere can hand the input, the checked-out frames and the output in
different formats (seen: checkouts as ARGB while input/output were BGRA); the
effect asks for checkouts in the render format and converts anything that
still differs to the output's byte order and bit depth.

## Measured

Synthetic clips with a known-correct answer (`../prototype`), PSNR vs a real
25p camera at 180°:

| 59.94p → 25p | Accuracy | Frame-to-frame | Pan-step variation |
|---|---|---|---|
| Premiere | 24.9 dB | 21.8 dB | 9.8 px |
| Blur only (exact timing off) | 30.5 dB | 26.0 dB | 9.8 px |
| Exact timing, DIS FAST (Normal before v0.10) | 38.1 dB | 35.0 dB | 0.16 px |
| Exact timing, Normal (DIS MEDIUM, GPU motion) | 38.6 dB | 35.4 dB | 0.10 px |
| Exact timing, High (RIFE) | 40.2 dB | 37.2 dB | 0.24 px |

50p → 25p: Premiere 28.1 dB, DIS FAST 38.8 dB, Normal 39.2 dB, High 40.5 dB.
GPU and CPU paths agree (`validate_cadence.py`). High offline at UHD
(RTX 4070): ~0.20 s RIFE + 0.03 s warping per frame (Normal: ~0.08 s). Samples:
8 scored 40.4 / 40.5 dB (59.94p / 50p) and look the same as 6 on a fast ball; 4
drop to 39.8 dB on 59.94p. Shrinking RIFE's analysis size below ~2 MP at UHD
costs 0.9-1.5 dB, so it stays. Speed-ups that didn't change the output: RIFE's
time inputs are cached on the GPU, the motion map goes to CUDA in ncnn's own
layout (no conversion), input preparation runs on all cores and outside the
GPU lock (Premiere renders frames in parallel).

Premiere 26, RTX 4070, UHD on a 25p timeline, per frame:

| Source | Motion (v0.9, CPU) | Fetch | Motion | Total |
|---|---|---|---|---|
| ProRes 59.94p | DIS FAST | 0.14 s | 0.08 s | **0.27 s** |
| ProRes 59.94p | DIS MEDIUM | 0.13 s | 0.28 s | 0.45 s |
| Long-GOP 10-bit 4:2:2 (XAVC) | DIS FAST | ~1 s | 0.06–0.1 s | ~1.2 s |

Measured before motion moved to the GPU (v0.10): there, DIS MEDIUM motion
logs ~9 ms per frame. Long-GOP UHD 59.94p in Premiere, wall clock per output
frame: 190 ms with CPU DIS FAST, 180 ms with GPU DIS MEDIUM (decoding sets the
pace).

Fetching dominates on long-GOP footage. Of the two frames fetched per output
frame, A is Premiere's own frame and comes from its cache (~35 ms); B is the
in-between frame Premiere would have dropped and has to be decoded just for
the effect (0.8–1.3 s). Reusing Premiere's input frame instead of fetching A
was tried and saved only those ~35 ms. ProRes or proxies are the fix.

DIS motion per UHD frame pair at 960 px (offline, 24 threads): MEDIUM 41 ms,
FAST 17 ms; on the synthetic 59.94p test FAST costs 0.4 dB vs MEDIUM. Running
the two directions in parallel gave no gain (DIS already uses all cores).

**GPU motion** (v0.10): the same DIS, ported (`gpu/DisFlowCuda.cuh`; Metal:
`gpu/DisFlowMetal.inl`) from OpenCV's source and run on the frames already
uploaded for the blur: area downscale + luma, pyramid, patch inverse search,
densification, variational refinement, then `RefineFlowEdges`. Inverse search
keeps the CPU version's order (8 stripes, each swept forward and back, every
patch starting from the best of its own and its finished neighbours' motion)
and runs it as a wavefront, one warp per patch on each anti-diagonal.
OpenCV's own OpenCL scheme (row scans, then Gauss-Newton per patch in
parallel) scored 0.6–0.8 dB worse, mostly at moving objects' outlines.
Offline, UHD from 59.94p, both directions + clean-up, RTX 4070:

| | CPU (24 threads) | GPU |
|---|---|---|
| DIS FAST | 45.7 ms | 5.8 ms |
| DIS MEDIUM (Normal) | 80.4 ms | 9.6 ms |

Same accuracy (`validate_cadence.py`): 59.94p MEDIUM 38.64 dB (CPU motion
38.62), FAST 38.25 (38.21); 50p MEDIUM 39.20 (39.18), FAST 38.79 (38.79).
The debug log shows `gpu motion` ms; if it fails the effect uses the CPU
motion and logs why.

**GPU engine throughput** (Dec 2026, `gpu/GpuMotionBlur.cu`,
`gpu/DisFlowCuda.cuh`; CUDA only so far). Premiere renders a dozen frames in
parallel but the engine takes one call at a time, so the time a call holds it
sets the pace wherever decoding doesn't.
- *Motion estimates in one batch.* An output frame needs four (on a source
  frame) to six raw motion estimates. One after another they took ~4.5 ms
  each on an RTX 4070 and a 5070 Ti alike: ~380 small kernel launches and a
  patch search that is serial by nature, not arithmetic. The kernels now take
  the flow's index from the grid (`BatchIn`), so all of a frame's estimates
  share one set of launches. Same output, byte for byte.
- *Frames that only feed the motion aren't uploaded twice.* The blur reads A
  (and B between source frames); the frame before A, the one after B, B on a
  source frame and the playback neighbour are only reduced to the 960 px
  analysis image. Each frame carries an id (`HostImage::id`: effect instance
  + source frame) and the engine keeps the last 16 prepared analysis frames
  (~6 MB each), so such a frame prepared by a neighbouring output frame's
  render is used from there. A fingerprint of 4096 sampled pixels guards
  against new content under an old id (an effect changed ahead of this one);
  entries expire after 4 s. Same output.
- *Buffers keep their memory* across frame sizes (full frames, 1/2 and 1/4
  playback and thumbnails alternate within a session).

Offline (`oe_gpu_offline`, RTX 5070 Ti, UHD, own CUDA context; "whole call" =
uploads + GPU + download, i.e. how long the engine is held):

| per output frame | motion before | after | whole call before | after |
|---|---|---|---|---|
| Normal, 8-bit, 50p → 25p (4 estimates) | 17.5 ms | 5.6 ms | 32.5 ms | 18.5 ms |
| Normal, 8-bit, 59.94p → 25p (6 estimates) | 26.6 ms | 6.5 ms | 49.7 ms | 27.2 ms |
| Normal, 32-bit float, 50p → 25p | 18.0 ms | 5.7 ms | 57.7 ms | 36.4 ms |
| Normal, 32-bit float, 59.94p → 25p | 26.5 ms | 6.7 ms | 80.2 ms | 51.2 ms |
| Fast playback, 8-bit (1 estimate) | 5.3 ms | 4.8 ms | 18.2 ms | 15.5 ms |

(The test clip moves a lot: the blur itself is 5-11 ms of each whole call
here, ~1 ms on ordinary footage. In Premiere, uploads and the download are
slower than offline: ~6 ms per 8-bit UHD frame and ~16 ms in float in a
Nov 2026 log, so the skipped upload counts for more there.)

**Fast playback** keeps a copy of every input frame; its buffers are now
reused (a fresh 33 MB allocation per frame on a dozen threads cost 25-75 ms
in a Nov 2026 log, more than the copy itself) and a short-lived clean-up
thread frees them ~1.5 s after playback stops (before, up to 24 UHD frames
stayed until the next playback).

**Tried, not adopted:**
- *Rounding RIFE's sample times so its time maps repeat on 59.94p → 25p*
  (they only repeat on 2:1 cadences): ~6 ms per frame saved, but every sample
  moves by up to 1/128 frame. Left exact.
- *NVIDIA optical-flow hardware for motion* (the "Fast" quality up to v0.7):
  scored well on smooth synthetic textures but mis-tracked fine repeating
  patterns (checked shirts), and wasn't faster in Premiere because fetching
  dominates. The GPU motion since v0.10 is DIS itself on the GPU instead, so
  it keeps DIS's behaviour on such patterns.
- *Edge reconstruction filters* (McGuire 2012 style): 0.3–1.7 dB *worse* than
  the plain gather; gated to motion boundaries only +0.1–0.2 dB
  (`../prototype/validate_edges.py`). Proper edge handling needs to know which
  object is in front (RSMB Pro asks for a matte); Quality High handles it
  instead by building real in-between frames.
- *Three-frame motion with occlusion handling* (motion from the frame before A
  too, for a two-sided blur and for background hidden on one side): a fast
  object's streak ended in a hard edge wherever a pixel's motion switched;
  per-pixel motion can't draw an object's streak over a sharp background.

## Build / install

```
..\deps\setup_opencv.bat   # once: vcpkg + static OpenCV (core/imgproc/video) + ncnn (Vulkan)
..\deps\setup_rife.bat     # once: RIFE v4.6 model -> ..\deps\rife (build.bat copies it next to the .aex)
build.bat                  # -> build\OneEighty.aex + offline test tools
install.bat                # once, as admin: junction Adobe\Common\Plug-ins\7.0\MediaCore\OneEighty -> build\
```
Needs the VS 2022 Build Tools, the CUDA toolkit (v13.4 or `CUDA_PATH`) and the
After Effects SDK in `..\sdk\ae`. At runtime only the NVIDIA driver is needed
for the GPU path (Vulkan for Quality High comes with it); the plugin loads and
runs CPU-only without it. Close Premiere
before rebuilding (it locks the .aex); restart it to load the new build.

## macOS (on hold since v0.11.0)

**Status, Dec 2026.** v0.11.0 is the last version built and tested on a Mac;
the branch `mac-v0.11` points at it. The Mac code stays in `main`, but
everything since has been written and tested on Windows only, so expect to fix
things before it builds again. For whoever picks it up:

- *Shared code that changed and has never been compiled on macOS:*
  `OneEighty.cpp` (playback frame store with its clean-up thread, cut guard,
  frame ids, new controls), `MotionBlur.cpp/.h` (`FindCuts`), `rife/RifeFlow`
  and `rife/RifeShutter` (all segments in one call, shared passes),
  `gpu/GpuMotionBlur.h` (new virtuals with defaults, `HostImage::id`,
  `TimeSample` scale factors), `tools/oe_gpu_offline.cpp`. `rife/RifeTrt.*` is
  Windows only and not in `CMakeLists.txt`.
- *What the Metal engine doesn't have (CUDA only):* the batched motion
  estimates (`BatchIn` in `gpu/DisFlowCuda.cuh`; the same change fits
  `DisFlowMetal.inl`), reuse of motion-only frames (`HostImage::id`), the scale
  factors that let samples share a RIFE pass (three floats in the warp kernel;
  until then `ScalesSampleFields()` is false and every sample runs the
  network), and `ProcessShutter` (fields made on the device).
- *Controls that do nothing on macOS:* **High RIFE passes** and **High
  engine**. Quality defaults to High, which on macOS means RIFE through
  MoltenVK, the slowest path there: Normal would be the sensible Mac default.
- *The Mac counterpart of the TensorRT engine* would be Core ML: the reworked
  network (`deps/make_rife_trt_models.py`: frames and time in, motion and mask
  out) is the natural starting point for a conversion. Untried.
- *CI:* `.github/workflows/macos.yml` no longer runs on pushes to `main`; run
  it by hand (Actions > macOS build > Run workflow) or push a branch named
  `mac...`.

Apple Silicon only. Metal engine (`gpu/MetalMotionBlur.mm`, a port of
`gpu/GpuMotionBlur.cu`) and Quality High (ncnn through MoltenVK, warping in
Metal; not on Apple's paravirtual GPU, whose driver crashes). GPU motion in
Metal (`gpu/DisFlowMetal.inl`) is new in v0.10; it compiles as its own
library, so if it fails the blur still runs on Metal with CPU motion.

OS-specific code lives in `Platform.h` (`Platform_win.cpp` / `Platform_mac.mm`):
log path (`~/Library/Logs/OneEighty.log` on macOS), update cache
(`~/Library/Application Support/OneEighty/update.txt`), HTTPS (NSURLSession),
message boxes (NSAlert) and the update-check opt-out
(`defaults write com.thinkvp.OneEighty DisableUpdateCheck -bool true`, or the
same key in a managed profile, besides the environment variable).

Build on a Mac:
```
deps/setup_deps_mac.sh          # once: vcpkg + static OpenCV (arm64, macOS 12+)
cmake -S plugin -B plugin/build-mac -DCMAKE_BUILD_TYPE=Release
cmake --build plugin/build-mac  # -> plugin/build-mac/OneEighty.plugin (ad-hoc signed)
```
Needs the Xcode command line tools and CMake. GitHub Actions builds the same
(`.github/workflows/macos.yml`, on pushes to `mac...` branches, pull requests
and by hand; the SDK comes from a private repo, see the comment at the top of
that file) and attaches `OneEighty-mac-arm64.zip`.

Install for testing (Premiere closed):
```
xattr -dr com.apple.quarantine OneEighty.plugin   # if it was downloaded
sudo cp -R OneEighty.plugin "/Library/Application Support/Adobe/Common/Plug-ins/7.0/MediaCore/"
```

## Offline tests

Raw BGRA frames in and out, processed as the effect does (`build\`):

- `oe_offline in.bgra W H srcFps outFps out.bgra [srcShutter targetShutter [mipThreshold]]`: CPU path
- `oe_gpu_offline in.bgra W H srcFps outFps out.bgra [mipThreshold]`: GPU path (DIS motion, CUDA blur)
- `oe_update_test`: the update check against GitHub

Environment: `OE_EXACT=0` exact frame timing off; `OE_QUALITY=high` Quality
High, RIFE (`OE_SAMPLES=n`, `OE_RIFE_PIXELS=n`, `OE_RIFE_MODEL=dir`);
`OE_DIS=fast` DIS FAST preset instead of MEDIUM; `OE_EDGEFIX=0`
skip the motion-boundary clean-up; GPU tool: `OE_GPUFLOW=1` motion on the GPU
(the effect's default) instead of OpenCV DIS on the CPU; `OE_FLOAT=1`
32-bit float (`2` on the GPU tool: input ×1.5 to check values above 1.0 pass
through); GPU tool only: `OE_ARGB=1` ARGB bytes, `OE_VIEW=1` motion-vector view.

`../prototype/validate_plugin.py`, `validate_cadence.py`, `validate_float.py`,
`validate_timing.py` and `validate_edges.py` score them against ground truth.
