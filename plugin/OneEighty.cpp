/*
    OneEighty Motion Blur: main effect (After Effects API).

    Premiere lets this effect check out its input at sub-frame times, so it can
    read the in-between source frames (Premiere's GPU filter API can't: it only
    delivers whole timeline frames). Frames are fetched here; with a GPU
    engine (CUDA, Metal) motion (DIS, MEDIUM preset; Quality High: RIFE
    in-between frames instead) and blur both run on the GPU ("gpu"; "hybrid" = CPU motion, GPU
    blur, the fallback), otherwise everything runs with OpenCV on the CPU.

    When high-frame-rate footage (50p, 59.94p) plays at 100% speed (or a
    slowed-down file is sped back up) on a lower rate timeline (25p), Premiere
    just drops frames, leaving each frame with far
    less motion blur than a normal 180 deg shutter. This effect reads the
    neighbouring source frames (Premiere supports checking out the layer at
    sub-frame times), estimates per-pixel motion with optical flow and smears
    each pixel along its path to add the missing shutter time.

    Debug log: %TEMP%\OneEighty.log (Windows), ~/Library/Logs/OneEighty.log (macOS)
*/

#include "OneEighty.h"
#include "MotionBlur.h"
#include "gpu/GpuMotionBlur.h"
#include "UpdateCheck.h"
#include "Platform.h"
#include "rife/RifeShutter.h"
#if defined(_WIN32) && defined(OE_TRT)
    #include "rife/RifeTrt.h"
#endif

#include <opencv2/video/tracking.hpp> // DIS presets

#include <algorithm>
#include <atomic>
#include <memory>
#include <string>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <map>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#ifdef _WIN32
    #include "PremiereGpu.h"
#endif

namespace
{

using oe::kPrTicksPerSecond;
using oe::Log;

// ----------------------------------------------------- source frame rate info
struct SourceInfo
{
    double fps = 0;        // source frame rate used for offsets/blur
    double mediaFps = 0;   // Premiere GetMediaFrameRate (= rate conformed to the timeline)
    double origFps = 0;    // Premiere GetOriginalClipFrameRate (= real source rate)
    double speed = 1.0;    // Premiere GetClipSpeed
    A_long instanceId = -1; // Premiere GetFilterInstanceID (-1: unknown)
    const char* source = "";
};

SourceInfo GetSourceInfo(PF_InData* in_data, PF_ParamDef* params[])
{
    SourceInfo si;
    if (in_data->appl_id == kAppID_Premiere && in_data->pica_basicP)
    {
        const void* p = nullptr;
        if (in_data->pica_basicP->AcquireSuite(kPFUtilitySuite, kPFUtilitySuiteVersion, &p) == kSPNoError && p)
        {
            const PF_UtilitySuite* u = static_cast<const PF_UtilitySuite*>(p);
            PrTime ticks = 0;
            if (u->GetMediaFrameRate && u->GetMediaFrameRate(in_data->effect_ref, &ticks) == PF_Err_NONE && ticks > 0)
                si.mediaFps = kPrTicksPerSecond / (double)ticks;
            ticks = 0;
            if (u->GetOriginalClipFrameRate &&
                u->GetOriginalClipFrameRate(in_data->effect_ref, &ticks) == PF_Err_NONE && ticks > 0)
                si.origFps = kPrTicksPerSecond / (double)ticks;
            double sp = 0;
            if (u->GetClipSpeed && u->GetClipSpeed(in_data->effect_ref, &sp) == PF_Err_NONE && sp != 0.0)
                si.speed = std::fabs(sp);
            A_long id = 0;
            if (u->GetFilterInstanceID && u->GetFilterInstanceID(in_data->effect_ref, &id) == PF_Err_NONE)
                si.instanceId = id;
            in_data->pica_basicP->ReleaseSuite(kPFUtilitySuite, kPFUtilitySuiteVersion);
        }
    }

    const double user = params[OE_SRC_FPS]->u.fs_d.value;
    if (user > 0)
    {
        si.fps = user;
        si.source = "user";
    }
    else if (si.origFps > 0)
    {
        si.fps = si.origFps;
        si.source = "host original clip rate";
    }
    else
    {
        si.fps = 2.0 * in_data->time_scale / std::max<double>(1.0, in_data->time_step);
        si.source = "guess 2x timeline";
    }
    return si;
}

// Byte order of 8-bit pixels: Premiere hands AE-API effects BGRA, AE uses ARGB.
oe::ChannelOrder PixelOrder(PF_InData* in_data, PF_LayerDef* world, unsigned* fourccOut)
{
    *fourccOut = 0;
    if (in_data->appl_id != kAppID_Premiere || !in_data->pica_basicP)
        return oe::kARGB;
    oe::ChannelOrder order = oe::kBGRA;
    const void* p = nullptr;
    if (in_data->pica_basicP->AcquireSuite(kPFPixelFormatSuite, kPFPixelFormatSuiteVersion1, &p) == kSPNoError && p)
    {
        const PF_PixelFormatSuite1* pf = static_cast<const PF_PixelFormatSuite1*>(p);
        PrPixelFormat fmt = PrPixelFormat_BGRA_4444_8u;
        if (pf->GetPixelFormat && pf->GetPixelFormat(world, &fmt) == PF_Err_NONE)
        {
            *fourccOut = (unsigned)fmt;
            if (fmt == PrPixelFormat_ARGB_4444_8u)
                order = oe::kARGB;
        }
        in_data->pica_basicP->ReleaseSuite(kPFPixelFormatSuite, kPFPixelFormatSuiteVersion1);
    }
    return order;
}

// Premiere 32-bit float BGRA (declared in GlobalSetup); everything else here is 8-bit.
inline bool IsFloatFormat(unsigned fourcc) { return fourcc == (unsigned)PrPixelFormat_BGRA_4444_32f; }

inline cv::Mat Wrap(const PF_LayerDef* w, bool isFloat)
{
    return cv::Mat(w->height, w->width, isFloat ? CV_32FC4 : CV_8UC4, w->data, (size_t)w->rowbytes);
}

bool Valid(const PF_LayerDef* w) { return w && w->data && w->width > 0 && w->height > 0; }
bool SameSize(const PF_LayerDef* a, const PF_LayerDef* b) { return a->width == b->width && a->height == b->height; }

// ------------------------------------------------------------- PF commands
PF_Err About(PF_InData* in_data, PF_OutData* out_data, PF_ParamDef*[], PF_LayerDef*)
{
    const oe::update::Status u = oe::update::Current();
    const char* upd = u.state == oe::update::State::Available ? "Update available: v"
                      : u.state == oe::update::State::UpToDate ? "Up to date (latest v"
                                                                : "Updates: not checked yet";
    const std::string tail = u.state == oe::update::State::Available ? u.latest
                             : u.state == oe::update::State::UpToDate ? u.latest + ")"
                                                                       : "";
    PF_SPRINTF(out_data->return_msg, "%s v%s\r%s\r\r%s%s\rgithub.com/thinkvp/OneEighty", OE_NAME,
               oe::update::CurrentVersion().c_str(), OE_DESCRIPTION, upd, tail.c_str());
    return PF_Err_NONE;
}

PF_Err GlobalSetup(PF_InData* in_data, PF_OutData* out_data, PF_ParamDef*[], PF_LayerDef*)
{
    out_data->my_version = PF_VERSION(MAJOR_VERSION, MINOR_VERSION, BUG_VERSION, STAGE_VERSION, BUILD_VERSION);
    out_data->out_flags = PF_OutFlag_WIDE_TIME_INPUT | PF_OutFlag_SEND_UPDATE_PARAMS_UI;
    out_data->out_flags2 = PF_OutFlag2_SUPPORTS_THREADED_RENDERING;
    // Premiere: formats in order of preference. 32-bit float BGRA keeps the
    // clip in Premiere's 32-bit pipeline (no 8-bit banding on log/graded
    // footage, HDR values above 1.0 preserved); 8-bit BGRA is Premiere's native
    // 8-bit layout; 8-bit ARGB stays available as the implicit default.
    if (in_data->appl_id == kAppID_Premiere && in_data->pica_basicP)
    {
        const void* p = nullptr;
        if (in_data->pica_basicP->AcquireSuite(kPFPixelFormatSuite, kPFPixelFormatSuiteVersion1, &p) == kSPNoError && p)
        {
            const PF_PixelFormatSuite1* pf = static_cast<const PF_PixelFormatSuite1*>(p);
            if (pf->AddSupportedPixelFormat)
            {
                pf->AddSupportedPixelFormat(in_data->effect_ref, PrPixelFormat_BGRA_4444_32f);
                pf->AddSupportedPixelFormat(in_data->effect_ref, PrPixelFormat_BGRA_4444_8u);
            }
            in_data->pica_basicP->ReleaseSuite(kPFPixelFormatSuite, kPFPixelFormatSuiteVersion1);
        }
        // Checked-out frames otherwise arrive as ARGB while input/output are
        // BGRA; ask for the render format so no per-frame reorder is needed
        // (Render still reorders defensively if they differ).
        p = nullptr;
        if (in_data->pica_basicP->AcquireSuite(kPFUtilitySuite, kPFUtilitySuiteVersion, &p) == kSPNoError && p)
        {
            const PF_UtilitySuite* u = static_cast<const PF_UtilitySuite*>(p);
            if (u->EffectWantsCheckedOutFramesToMatchRenderPixelFormat)
                u->EffectWantsCheckedOutFramesToMatchRenderPixelFormat(in_data->effect_ref);
            in_data->pica_basicP->ReleaseSuite(kPFUtilitySuite, kPFUtilitySuiteVersion);
        }
    }
    Log("GlobalSetup appl_id=%c%c%c%c version=%d.%d", (char)(in_data->appl_id >> 24), (char)(in_data->appl_id >> 16),
        (char)(in_data->appl_id >> 8), (char)in_data->appl_id, MAJOR_VERSION, MINOR_VERSION);
    return PF_Err_NONE;
}

PF_Err ParamsSetup(PF_InData* in_data, PF_OutData* out_data, PF_ParamDef*[], PF_LayerDef*)
{
    PF_Err err = PF_Err_NONE;
    PF_ParamDef def;

    // ---- main controls (order must match the OE_* indices)
    AEFX_CLR_STRUCT(def);
    // Slider 90-360: at or below the footage's own exposure (90 deg for 50p shot at 180,
    // 75 for 59.94p) there is no blur to add. Typed values 0-720 are still accepted.
    PF_ADD_FLOAT_SLIDERX("Shutter angle", 0, 720, 90, 360, 180, PF_Precision_INTEGER, 0, 0, OE_TARGET_SHUTTER_DISK_ID);

    AEFX_CLR_STRUCT(def);
    PF_ADD_POPUP("Quality", OE_QUALITY_COUNT, OE_QUALITY_DEFAULT, OE_QUALITY_CHOICES, OE_QUALITY_DISK_ID);

    AEFX_CLR_STRUCT(def);
    PF_ADD_CHECKBOXX("Exact frame timing", TRUE, 0, OE_EXACT_TIMING_DISK_ID);

    // ---- Advanced (collapsed)
    PF_ADD_TOPICX("Advanced", PF_ParamFlag_START_COLLAPSED, OE_ADV_START_DISK_ID);

    // On: playback (and reduced playback resolution) without in-between
    // frames, near real time; paused frames, rendered previews and exports
    // always use Quality as set. Off: playback as exact as the export, slowly.
    AEFX_CLR_STRUCT(def);
    PF_ADD_CHECKBOXX("Fast playback", TRUE, 0, OE_FAST_PLAYBACK_DISK_ID);

    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("High samples", OE_RIFE_SAMPLES_MIN, OE_RIFE_SAMPLES_MAX, OE_RIFE_SAMPLES_MIN,
                         OE_RIFE_SAMPLES_SLIDER_MAX, OE_RIFE_SAMPLES_DEFAULT, PF_Precision_INTEGER, 0, 0,
                         OE_RIFE_SAMPLES_DISK_ID);

    AEFX_CLR_STRUCT(def);
    PF_ADD_POPUP("High analysis size", OE_RIFE_SIZE_COUNT, OE_RIFE_SIZE_1080, OE_RIFE_SIZE_CHOICES,
                 OE_RIFE_SIZE_DISK_ID);

    // (see OE_RIFE_PASSES_CHOICES in OneEightyParams.h)
    AEFX_CLR_STRUCT(def);
    PF_ADD_POPUP("High RIFE passes", OE_RIFE_PASSES_COUNT, OE_RIFE_PASSES_DEFAULT, OE_RIFE_PASSES_CHOICES,
                 OE_RIFE_PASSES_DISK_ID);

    // (see OE_RIFE_ENGINE_CHOICES in OneEightyParams.h)
    AEFX_CLR_STRUCT(def);
    PF_ADD_POPUP("High engine", OE_RIFE_ENGINE_COUNT, OE_RIFE_ENGINE_DEFAULT, OE_RIFE_ENGINE_CHOICES,
                 OE_RIFE_ENGINE_DISK_ID);

    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Source shutter angle", 1, 360, 1, 360, 180, PF_Precision_INTEGER, 0, 0,
                         OE_SRC_SHUTTER_DISK_ID);

    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Source fps (0 = auto)", 0, 1000, 0, 120, 0, PF_Precision_HUNDREDTHS, 0, 0,
                         OE_SRC_FPS_DISK_ID);

    AEFX_CLR_STRUCT(def);
    PF_ADD_POPUP("View", OE_VIEW_COUNT, OE_VIEW_RESULT, OE_VIEW_CHOICES, OE_VIEW_DISK_ID);

    AEFX_CLR_STRUCT(def);
    PF_ADD_CHECKBOXX("Force CPU", FALSE, 0, OE_FORCE_CPU_DISK_ID);

    AEFX_CLR_STRUCT(def);
    PF_ADD_CHECKBOXX("Write debug log", FALSE, 0, OE_LOG_DISK_ID);

    PF_ADD_BUTTON("Updates", "Check for updates", 0, PF_ParamFlag_SUPERVISE, OE_UPDATE_BUTTON_DISK_ID);

    AEFX_CLR_STRUCT(def);
    PF_END_TOPIC(OE_ADV_END_DISK_ID);

    out_data->num_params = OE_NUM_PARAMS;
    return err;
}

// ---------------------------------------------------------------- GPU engine
// Hybrid path: one GPU engine for the CPU effect. Windows, Premiere: CUDA in
// Premiere's own context (PremiereEngine); elsewhere a context of its own on
// device 0 (Metal on macOS). Created on first use; a failure is remembered
// (CPU maths then).
std::mutex gEngineMutex;
std::unique_ptr<oe::gpu::Engine> gEngine;
bool gEngineTried = false;

// ONEEIGHTY_NO_GPU=1: never touch the GPU (CPU maths everywhere), for telling
// OneEighty's GPU use apart from other trouble in the host.
bool GpuDisabledByEnv()
{
    static const bool off = [] {
        char v[8] = {0};
#ifdef _WIN32
        size_t len = 0;
        getenv_s(&len, v, sizeof(v), "ONEEIGHTY_NO_GPU");
#else
        if (const char* e = std::getenv("ONEEIGHTY_NO_GPU"))
            snprintf(v, sizeof(v), "%s", e);
#endif
        if (v[0] && v[0] != '0')
        {
            Log("[hybrid] GPU engine off (ONEEIGHTY_NO_GPU=%s) -> CPU maths", v);
            return true;
        }
        return false;
    }();
    return off;
}

#ifdef _WIN32
// Premiere's GPU through its MediaCore GPU Device Suite (see
// oe::gpu::HostDevice): Premiere 26 renders third-party GPU effects (e.g.
// ProMatch) on the CPU for the whole session if another CUDA context appears
// in the process before it has set them up, as when a project opens on a
// OneEighty clip. So in Premiere the engine never creates a context: it works
// in Premiere's, with Premiere's exclusive access to the device held around
// each call and its device memory from Premiere. (Frames still come through
// the AE API: Premiere's GPU filter API only delivers whole timeline frames.)
const void* gPrGpuSuite = nullptr; // PrSDKGPUDeviceSuite, acquired once, kept for the session
bool gPrGpuSuiteTried = false;
void* gPrContext = nullptr;                  // Premiere's CUDA context the engine below works in
oe::gpu::Engine* gPrEngine = nullptr;        // leaked on purpose, as its host device: both live
                                             // until the process exits (no CUDA from static destructors)
bool gPrWaitLogged = false;
std::chrono::steady_clock::time_point gPrEngineAt; // when gPrEngine was created (RifeEngine waits on it)

// nullptr: no suite (then the effect makes its own context, as in After Effects).
// Sets *wait when Premiere has no CUDA context yet: CPU for this frame, ask again next.
oe::gpu::Engine* PremiereEngine(PF_InData* in_data, bool* wait)
{
    *wait = false;
    if (!gPrGpuSuiteTried)
    {
        gPrGpuSuiteTried = true;
        const void* p = nullptr;
        if (in_data->pica_basicP &&
            in_data->pica_basicP->AcquireSuite(oe::premiere::GpuDeviceSuiteName(),
                                               oe::premiere::GpuDeviceSuiteVersion(), &p) == kSPNoError &&
            p)
            gPrGpuSuite = p;
        else
            Log("[hybrid] Premiere's GPU Device Suite unavailable -> own CUDA context");
    }
    if (!gPrGpuSuite)
        return nullptr;
    const oe::premiere::GpuDeviceInfo info = oe::premiere::DeviceInfo(gPrGpuSuite);
    if (info.err || !info.cuda || !info.context || !info.meetsMinimum)
    {
        if (!gPrWaitLogged)
        {
            gPrWaitLogged = true;
            Log("[hybrid] Premiere's GPU not ready (err=%d framework=%d context=%p min=%d) -> CPU until it is",
                info.err, info.framework, info.context, info.meetsMinimum ? 1 : 0);
        }
        *wait = true;
        return nullptr;
    }
    if (info.context != gPrContext)
    {
        // first time, or Premiere replaced its context (an old engine's memory went with the old one)
        gPrContext = info.context;
        gPrWaitLogged = false;
        std::string err;
        oe::gpu::HostDevice* dev = oe::premiere::MakeHostDevice(gPrGpuSuite, gPrContext).release();
        gPrEngine = oe::gpu::Engine::CreateOnHostDevice(dev, &err).release();
        gPrEngineAt = std::chrono::steady_clock::now();
        if (gPrEngine)
            Log("[hybrid] GPU engine ready in Premiere's context (%s)", gPrEngine->Describe().c_str());
        else
            Log("[hybrid] GPU engine unavailable in Premiere's context (%s) -> CPU maths", err.c_str());
    }
    if (!gPrEngine)
        *wait = true; // failed on this context: CPU, without falling back to a context of our own
    return gPrEngine;
}
#endif

oe::gpu::Engine* HybridEngine(PF_InData* in_data)
{
    std::lock_guard<std::mutex> lock(gEngineMutex);
    if (GpuDisabledByEnv())
        return nullptr;
#ifdef _WIN32
    if (in_data->appl_id == kAppID_Premiere)
    {
        bool wait = false;
        if (oe::gpu::Engine* e = PremiereEngine(in_data, &wait))
            return e;
        if (wait)
            return nullptr;
    }
#else
    (void)in_data;
#endif
    if (!gEngineTried)
    {
        gEngineTried = true;
        std::string err;
        gEngine = oe::gpu::Engine::Create(&err);
        if (gEngine)
            Log("[hybrid] GPU engine ready (%s)", gEngine->Describe().empty() ? "CUDA" : gEngine->Describe().c_str());
        else
            Log("[hybrid] GPU engine unavailable (%s) -> CPU maths", err.c_str());
    }
    return gEngine.get();
}

// Quality High: RIFE on the GPU through Vulkan (rife/RifeFlow.h), model in
// rife-v4.6 next to the plugin. Created on first use; a failure is remembered
// (High then renders as Normal).
std::unique_ptr<oe::rife::Engine> gRife;
bool gRifeTried = false;

oe::rife::Engine* RifeEngine()
{
#ifdef _WIN32
    // RIFE runs on its own Vulkan device. Started in the same second as
    // Premiere's GPU set-up (a project opening on a Quality High clip), it
    // knocked Premiere's third-party GPU effects to the CPU for the session,
    // like a CUDA context of our own did (see PremiereEngine). So in Premiere
    // its first start waits until Premiere's context has been up a while; the
    // render that needs it waits too (High stays High).
    constexpr auto kRifeDelay = std::chrono::seconds(10);
    for (bool logged = false;;)
    {
        std::chrono::steady_clock::duration left{};
        {
            std::lock_guard<std::mutex> lock(gEngineMutex);
            if (gRifeTried || !gPrEngine)
                break;
            left = gPrEngineAt + kRifeDelay - std::chrono::steady_clock::now();
        }
        if (left <= std::chrono::steady_clock::duration::zero())
            break;
        if (!logged)
        {
            logged = true;
            Log("[rife] waiting %.1f s for Premiere's GPU set-up before starting RIFE",
                std::chrono::duration<double>(left).count());
        }
        std::this_thread::sleep_for(std::min<std::chrono::steady_clock::duration>(left, std::chrono::milliseconds(250)));
    }
#endif
    std::lock_guard<std::mutex> lock(gEngineMutex);
    if (!gRifeTried)
    {
        gRifeTried = true;
        std::string err;
        // logged first so a crash during setup still shows where it happened
        Log("[rife] starting RIFE (Vulkan)");
        gRife = oe::rife::Engine::Create(oe::rife::DefaultModelDir(), &err);
        if (gRife)
            Log("[rife] RIFE ready");
        else
            Log("[rife] RIFE unavailable (%s) -> High renders as Normal", err.c_str());
    }
    return gRife.get();
}

#if defined(_WIN32) && defined(OE_TRT)
// Quality High through TensorRT for RTX (the Advanced "High engine" control's
// default; rife/RifeTrt.h). It runs inside the GPU engine's CUDA context
// (Premiere's own), so unlike RifeEngine it needs no Vulkan device and no
// waiting for Premiere's GPU set-up. Created on first use; nullptr when its
// files are missing or it has failed (High then uses the standard engine).
std::unique_ptr<oe::rife::Engine> gTrt;
bool gTrtTried = false;
bool gTrtFailed = false;
bool gTrtDescribed = false;

oe::rife::Engine* TrtRife()
{
    std::lock_guard<std::mutex> lock(gEngineMutex);
    if (!gTrtTried)
    {
        gTrtTried = true;
        std::string err;
        gTrt = oe::rife::CreateTrtNextToPlugin(&err);
        if (gTrt)
            Log("[rife] TensorRT for RTX: found; it starts with the first frame");
        else
            Log("[rife] TensorRT for RTX unavailable (%s) -> standard engine", err.c_str());
    }
    return gTrtFailed ? nullptr : gTrt.get();
}

// After a render through it: its start-up note once, or its failure (the
// standard engine then takes over, starting with the same frame: see Render).
void TrtRifeResult(oe::rife::Engine* e, bool ok, const std::string& err)
{
    std::lock_guard<std::mutex> lock(gEngineMutex);
    if (!ok && !gTrtFailed)
    {
        gTrtFailed = true;
        Log("[rife] TensorRT for RTX failed (%s) -> standard engine", err.c_str());
    }
    else if (ok && !gTrtDescribed)
    {
        gTrtDescribed = true;
        Log("[rife] %s", e->Describe().c_str());
    }
}
#endif

bool SameOrder(const oe::ChannelOrder& a, const oe::ChannelOrder& b)
{
    return a.r == b.r && a.g == b.g && a.b == b.b && a.a == b.a;
}

// src (byte order `from`) returned in the output's byte order and bit depth
// (a copy only when something differs; float is 0..1 = 8-bit 0..255).
cv::Mat Conform(const cv::Mat& src, const oe::ChannelOrder& from, const oe::ChannelOrder& to, bool toFloat)
{
    cv::Mat m = src;
    if (toFloat && m.depth() != CV_32F)
        m.convertTo(m, CV_32FC4, 1.0 / 255.0);
    else if (!toFloat && m.depth() == CV_32F)
        m.convertTo(m, CV_8UC4, 255.0);
    if (SameOrder(from, to))
        return m;
    cv::Mat dst(m.size(), m.type());
    const int pairs[] = {from.r, to.r, from.g, to.g, from.b, to.b, from.a, to.a};
    cv::mixChannels(&m, 1, &dst, 1, pairs, 4);
    return dst;
}

// Names a source frame of an effect instance for the GPU engine
// (oe::gpu::HostImage::id): the same frame gets the same number in every
// render, so the engine can reuse a frame it has already prepared for the
// motion instead of taking it again. `kind` keeps the full path's frames and
// the playback path's apart (they are numbered differently). 0 = no id.
unsigned long long FrameId(A_long instance, long long frame, long long rateMilli, unsigned kind)
{
    if (instance < 0)
        return 0;
    unsigned long long h = 0x9E3779B97F4A7C15ull * ((unsigned long long)(unsigned)instance + 1);
    for (const unsigned long long v : {(unsigned long long)frame, (unsigned long long)rateMilli, (unsigned long long)kind})
    {
        h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h *= 0xFF51AFD7ED558CCDull;
        h ^= h >> 33;
    }
    return h | 1;
}
constexpr unsigned kIdFetched = 1, kIdPlayback = 2;

using oe::SampledDiff; // mean |a-b| per channel (0..255) on a 64x64 sample grid; -1 if not comparable

// Exact frame timing works out which source frames to fetch from the effect's
// time. On some speed-changed clip instances (measured: a 30p file at 200%)
// that lands one source frame away from the frame Premiere itself shows at
// that moment, so at a 2:1 cadence the ball that touches the ground in
// Premiere's frame was shown just before / after the bounce. Per effect
// instance we learn that offset (in source frames) by comparing Premiere's own
// frame with the fetched ones, on frames that sit exactly on a source frame,
// and shift the plan by it.
struct FrameOffset
{
    int k = 0;          // source frames to add to the computed plan
    int unexplained = 0; // mismatches no nearby frame explained (e.g. effects before this one)
};
std::mutex gOffsetMutex;
std::map<A_long, FrameOffset> gOffsets;
constexpr double kSameFrame = 0.6;    // SampledDiff of the same frame: 0 (allow 8-bit/float rounding)
constexpr int kMaxUnexplained = 3;    // then stop probing for that instance

FrameOffset GetFrameOffset(A_long id)
{
    if (id < 0)
        return {};
    std::lock_guard<std::mutex> lock(gOffsetMutex);
    return gOffsets[id];
}

void SetFrameOffset(A_long id, const FrameOffset& o)
{
    if (id < 0)
        return;
    std::lock_guard<std::mutex> lock(gOffsetMutex);
    gOffsets[id] = o;
}

// ------------------------------------------------- fast path (playback)
// Exact timing needs source frames Premiere never shows, and each checkout of
// one costs it ~0.5 s (long-GOP footage). The fast path needs none: the effect
// keeps a copy of each input frame it is handed and builds the frame from
// Premiere's own frame and the nearest kept neighbours, normally the
// neighbouring output frames' (an output interval apart, e.g. 2 source frames
// for 50p on 25p): motion between them, the blur scaled to that gap and
// centred on the exact output time. Less exact than the full path (no
// in-between frames: 38.1 vs 39.3 dB on the 50p test, 35.6 vs 38.6 on 59.94p,
// and visibly worse in a Nov 2026 test as a Quality option for exports, so
// it stays a playback aid). Used during playback (Premiere asks for low
// quality then, 8-bit: measured in Premiere 26.3, while paused frames,
// rendered previews and exports come at high quality) and at reduced
// resolution (1/2, 1/4). Copies are kept briefly, so a frame re-rendered after
// an edit upstream (playback stopped) finds none and takes the full path; a
// playback frame with none (the first of a playback) goes out unblurred.
struct PreviewFrame
{
    double time;         // effect time, seconds
    long long frame;     // the source frame Premiere handed over (nearest to the output time)
    unsigned fourcc;     // the output format it was conformed to
    int width, height;
    long long rateMilli; // source fps x 1000
    std::chrono::steady_clock::time_point kept;
    std::shared_ptr<const cv::Mat> m;
};
constexpr auto kPreviewKeep = std::chrono::milliseconds(1500);
constexpr double kPreviewBudget = 1.5e9;     // bytes of kept frames per instance (UHD float: 11 frames)
constexpr long long kPreviewMaxGap = 4;      // source frames
constexpr auto kPreviewWait = std::chrono::milliseconds(80); // for a neighbour rendered alongside
constexpr size_t kPreviewSpares = 12;        // released frame buffers held for reuse (see KeptCopy)
constexpr auto kPreviewSpareKeep = std::chrono::milliseconds(3000);

// The kept frames and their spare buffers. Never destroyed (the clean-up
// thread and the frames' deleters may still run while the process exits).
// Lock order: mu, then poolMu.
struct PreviewStore
{
    std::mutex mu;
    std::condition_variable cv;
    std::map<A_long, std::vector<PreviewFrame>> frames; // per effect instance, oldest first
    std::mutex poolMu;
    struct Spare
    {
        cv::Mat m;
        std::chrono::steady_clock::time_point at;
    };
    std::vector<Spare> spare; // buffers of released frames
    // the clean-up thread (PreviewJanitor); these under poolMu
    std::thread janitorThread;
    bool janitor = false; // it is running
    bool stop = false;    // asked to end now (the effect is being unloaded)
    std::condition_variable stopCv;
};
PreviewStore& Preview()
{
    static PreviewStore* s = new PreviewStore;
    return *s;
}

bool SamePreviewFormat(const PreviewFrame& a, const PreviewFrame& b)
{
    return a.fourcc == b.fourcc && a.width == b.width && a.height == b.height && a.rateMilli == b.rateMilli;
}

// Frees what playback leaves behind: kept frames past kPreviewKeep (up to 24
// UHD frames, ~800 MB, otherwise held until the next playback) and spare
// buffers nobody reused. Started with the first kept frame, ends when both
// are gone.
void PreviewJanitor()
{
    PreviewStore& ps = Preview();
    for (;;)
    {
        {
            std::unique_lock<std::mutex> lk(ps.poolMu);
            ps.stopCv.wait_for(lk, std::chrono::milliseconds(500), [&] { return ps.stop; });
            if (ps.stop)
            {
                ps.janitor = false;
                return;
            }
        }
        const auto now = std::chrono::steady_clock::now();
        std::vector<PreviewFrame> expired; // released after the lock
        {
            std::lock_guard<std::mutex> lock(ps.mu);
            for (auto it = ps.frames.begin(); it != ps.frames.end();)
            {
                auto& v = it->second;
                for (PreviewFrame& o : v)
                    if (now - o.kept > kPreviewKeep)
                        expired.push_back(std::move(o));
                v.erase(std::remove_if(v.begin(), v.end(), [](const PreviewFrame& o) { return !o.m; }), v.end());
                it = v.empty() ? ps.frames.erase(it) : std::next(it);
            }
        }
        expired.clear();
        std::vector<cv::Mat> idle; // freed after the locks
        {
            std::lock_guard<std::mutex> lock(ps.mu);
            std::lock_guard<std::mutex> poolLock(ps.poolMu);
            for (auto it = ps.spare.begin(); it != ps.spare.end();)
                if (now - it->at > kPreviewSpareKeep)
                {
                    idle.push_back(std::move(it->m));
                    it = ps.spare.erase(it);
                }
                else
                    ++it;
            if (ps.frames.empty() && ps.spare.empty())
            {
                ps.janitor = false;
                return;
            }
        }
    }
}

void KeepPreviewFrame(A_long instance, PreviewFrame f)
{
    const double bytes = (double)f.m->total() * (double)f.m->elemSize();
    const size_t maxFrames = (size_t)std::clamp(kPreviewBudget / std::max(bytes, 1.0), 4.0, 24.0);
    PreviewStore& ps = Preview();
    std::lock_guard<std::mutex> lock(ps.mu);
    for (auto it = ps.frames.begin(); it != ps.frames.end();)
    {
        auto& v = it->second;
        v.erase(std::remove_if(v.begin(), v.end(),
                               [&](const PreviewFrame& o) {
                                   return f.kept - o.kept > kPreviewKeep ||
                                          (it->first == instance && o.time == f.time && SamePreviewFormat(o, f));
                               }),
                v.end());
        it = v.empty() ? ps.frames.erase(it) : std::next(it);
    }
    auto& v = ps.frames[instance];
    v.push_back(std::move(f));
    while (v.size() > maxFrames)
        v.erase(v.begin());
    ps.cv.notify_all();
    std::lock_guard<std::mutex> poolLock(ps.poolMu);
    if (!ps.janitor && !ps.stop)
    {
        try
        {
            if (ps.janitorThread.joinable())
                ps.janitorThread.join(); // an earlier one that has ended
            ps.janitorThread = std::thread(PreviewJanitor);
            ps.janitor = true;
        }
        catch (const std::exception&)
        {
            // no thread: the frames then stay until the next playback
        }
    }
}

// The effect is being unloaded: no thread of ours may outlive its code.
void StopPreviewJanitor()
{
    PreviewStore& ps = Preview();
    std::thread t;
    std::map<A_long, std::vector<PreviewFrame>> frames; // released after the locks
    {
        std::lock_guard<std::mutex> lock(ps.mu);
        std::lock_guard<std::mutex> poolLock(ps.poolMu);
        ps.stop = true;
        t = std::move(ps.janitorThread);
        frames.swap(ps.frames);
    }
    ps.stopCv.notify_all();
    if (t.joinable())
        t.join();
    frames.clear();
    std::vector<PreviewStore::Spare> spare;
    {
        std::lock_guard<std::mutex> poolLock(ps.poolMu);
        spare.swap(ps.spare);
        ps.stop = false; // (loaded again later: start afresh)
    }
}

// The nearest kept frames of the instance before and after f's source frame
// (1..kPreviewMaxGap source frames away), waiting up to `wait` for one.
struct PreviewNeighbours
{
    std::shared_ptr<const cv::Mat> prev, next;
    long long prevGap = 0, nextGap = 0; // source frames
};
PreviewNeighbours FindPreviewNeighbours(A_long instance, const PreviewFrame& f, std::chrono::milliseconds wait)
{
    PreviewStore& ps = Preview();
    std::unique_lock<std::mutex> lk(ps.mu);
    const auto deadline = std::chrono::steady_clock::now() + wait;
    for (;;)
    {
        PreviewNeighbours nb;
        const auto now = std::chrono::steady_clock::now();
        auto it = ps.frames.find(instance);
        if (it != ps.frames.end())
            for (const PreviewFrame& o : it->second)
            {
                if (!SamePreviewFormat(o, f) || now - o.kept > kPreviewKeep)
                    continue;
                const long long d = o.frame - f.frame;
                if (d < 0 && -d <= kPreviewMaxGap && (!nb.prev || -d < nb.prevGap))
                {
                    nb.prev = o.m;
                    nb.prevGap = -d;
                }
                else if (d > 0 && d <= kPreviewMaxGap && (!nb.next || d < nb.nextGap))
                {
                    nb.next = o.m;
                    nb.nextGap = d;
                }
            }
        if (nb.prev || nb.next)
            return nb;
        if (ps.cv.wait_until(lk, deadline) == std::cv_status::timeout)
            return nb;
    }
}

// A deep, top-down copy of a frame to keep (rows one by one: Premiere's frames
// may run bottom-up, negative row bytes held as a wrapped size_t step), in a
// buffer a released frame left behind when there is one: a fresh 33 MB
// allocation per playback frame, on a dozen render threads at once, cost more
// than the copy itself (its pages are faulted in one by one; 25-75 ms for
// "copy + lookup" in a Nov 2026 log at UHD). The buffer goes back to the
// spares when the last holder lets go.
std::shared_ptr<const cv::Mat> KeptCopy(const cv::Mat& src)
{
    PreviewStore& ps = Preview();
    cv::Mat dst;
    {
        std::lock_guard<std::mutex> lock(ps.poolMu);
        for (size_t i = ps.spare.size(); i-- > 0;)
        {
            const cv::Mat& m = ps.spare[i].m;
            if (m.rows == src.rows && m.cols == src.cols && m.type() == src.type())
            {
                dst = m;
                ps.spare.erase(ps.spare.begin() + i);
                break;
            }
        }
    }
    if (dst.empty())
        dst.create(src.rows, src.cols, src.type());
    const size_t rowLen = (size_t)src.cols * src.elemSize();
    for (int y = 0; y < src.rows; ++y)
        std::memcpy(dst.ptr(y), src.ptr(y), rowLen);
    // (if the shared_ptr can't be made, its constructor runs the deleter)
    return std::shared_ptr<const cv::Mat>(new cv::Mat(dst), [](const cv::Mat* m) {
        PreviewStore& store = Preview();
        {
            std::lock_guard<std::mutex> lock(store.poolMu);
            // (only while the clean-up thread runs: it is what frees unused spares)
            if (store.janitor && store.spare.size() < kPreviewSpares)
                store.spare.push_back({*m, std::chrono::steady_clock::now()});
        }
        delete m;
    });
}

PF_Err Render(PF_InData* in_data, PF_OutData* out_data, PF_ParamDef* params[], PF_LayerDef* output)
{
    using Clock = std::chrono::steady_clock;
    const auto tStart = Clock::now();

    PF_Err err = PF_Err_NONE, err2 = PF_Err_NONE;
    const int view = params[OE_VIEW]->u.pd.value;
    const bool forceCpu = params[OE_FORCE_CPU]->u.bd.value != 0;
    const bool exactTiming = params[OE_EXACT_TIMING]->u.bd.value != 0;
    const bool log = params[OE_LOG]->u.bd.value != 0;
    PF_LayerDef* curW = &params[OE_INPUT]->u.ld;
    oe::update::MaybeCheckInBackground(); // daily, background, never blocks (opt-out: see UpdateCheck.cpp)

    if (!Valid(curW) || !SameSize(curW, output))
        return PF_COPY(curW, output, NULL, NULL);

    const SourceInfo si = GetSourceInfo(in_data, params);
    const double timelineFps = (double)in_data->time_scale / std::max<A_long>(1, in_data->time_step);
    // Premiere gives an effect on a speed-changed clip its times in the clip's
    // own (media) time: at 200% each timeline frame advances the effect's clock
    // by two source frames (measured: S&Q 25p file at 200% -> current_time
    // steps of 2 frames while time_step stays one frame). So:
    //  - frame requests are spaced by the source rate alone (clipRate), and
    //  - the blur uses source frames per timeline second (srcRate = rate x speed).
    const double clipRate = si.fps;           // source frames per second of effect time
    const double srcRate = si.fps * si.speed; // source frames per second of timeline time

    // Times on a finer scale so sub-frame offsets are representable
    // (timeline scale 25: half a frame is 0.5 units).
    long long mult = 1000;
    while (mult > 1 && ((long long)std::llabs((long long)in_data->current_time) * mult > INT_MAX / 2 ||
                        (long long)in_data->time_scale * mult > INT_MAX / 2))
        mult /= 10;
    const long long S = (long long)in_data->time_scale * mult;
    const long long T = (long long)in_data->current_time * mult;
    const long long dt = std::max<long long>(1, std::llround((double)S / clipRate));

    // Frame plan. Exact: interpolate between source frames A = floor(p) and
    // B = A+1 around the output time p (source frames of clip time), shifted
    // by the instance's learned offset (see FrameOffset). Otherwise:
    // Premiere's frame plus neighbours one source interval away.
    const double p = (double)in_data->current_time / in_data->time_scale * clipRate;
    const double phase = p - std::floor(p + 1e-6);
    const bool pairPlan = exactTiming;
    const bool onSourceFrame = phase < 1e-3 || phase > 1.0 - 1e-3; // 2:1 cadences (200%, 50p -> 25p)
    FrameOffset offs = pairPlan && in_data->appl_id == kAppID_Premiere ? GetFrameOffset(si.instanceId) : FrameOffset{};
    // checkout time for a position in source frames relative to the output time
    auto at = [&](double frames) { return T + std::llround(frames * (double)S / clipRate); };
    long long t1, t2; // checkout times (units of S)
    if (pairPlan)
    {
        // a quarter frame past each frame's timestamp: robust to round/floor
        t1 = at(-phase + 0.25 + offs.k);
        t2 = at(1.0 - phase + 0.25 + offs.k);
    }
    else
    {
        t1 = T - dt;
        t2 = T + dt;
    }

    // Premiere can hand the input, the checked-out frames and the output in
    // different formats (seen: input BGRA, checkouts ARGB). Bring every frame
    // into the output's byte order and bit depth (8-bit or 32-bit float).
    unsigned fourcc = 0, fcIn = 0;
    const oe::ChannelOrder order = PixelOrder(in_data, output, &fourcc);
    const oe::ChannelOrder ordIn = PixelOrder(in_data, curW, &fcIn);
    const bool outFloat = IsFloatFormat(fourcc);
    const cv::Mat cur = Conform(Wrap(curW, IsFloatFormat(fcIn)), ordIn, order, outFloat);

    // Fast path: playback and reduced resolution (see PreviewFrame).
    const bool reduced = (double)in_data->downsample_x.num < (double)in_data->downsample_x.den ||
                         (double)in_data->downsample_y.num < (double)in_data->downsample_y.den;
    const bool playback = in_data->quality == PF_Quality_LO;
    const bool fastPlayback = params[OE_FAST_PLAYBACK]->u.bd.value != 0;
    if (fastPlayback && (reduced || playback) && in_data->appl_id == kAppID_Premiere && si.instanceId >= 0 &&
        !forceCpu)
    {
        // Premiere's frame: the source frame nearest the output time (shifted by the offset exact timing learned)
        const double pk = p + (pairPlan ? offs.k : 0);
        PreviewFrame pf{(double)in_data->current_time / in_data->time_scale, std::llround(pk), fourcc, cur.cols,
                        cur.rows, std::llround(clipRate * 1000.0), Clock::now(), nullptr};
        const char* fail = nullptr;
        PreviewNeighbours nb;
        double copyMs = 0;
        try
        {
            pf.m = KeptCopy(cur);
            copyMs = std::chrono::duration<double, std::milli>(Clock::now() - tStart).count();
            KeepPreviewFrame(si.instanceId, pf);
            nb = FindPreviewNeighbours(si.instanceId, pf, kPreviewWait);
            // one side only, the nearer (the previous frame on a tie): two-sided
            // motion doubles the motion work and an upload for little to see
            // in playback (measured, UHD: ~10 vs ~21 ms of GPU work per frame)
            if (nb.prev && nb.next)
            {
                if (nb.nextGap < nb.prevGap)
                    nb.prev.reset();
                else
                    nb.next.reset();
            }
        }
        catch (const std::exception&)
        {
            fail = "out of memory";
        }
        const double findMs = std::chrono::duration<double, std::milli>(Clock::now() - tStart).count();
        const bool pBgra = order.b == 0 && order.g == 1 && order.r == 2;
        const bool pArgb = order.a == 0 && order.r == 1 && order.g == 2 && order.b == 3;
        oe::gpu::Engine* peng = nullptr;
        if (!fail && !nb.prev && !nb.next && playback)
        {
            // playback with no neighbour kept yet (its first frame, a jump):
            // Premiere's frame unblurred for this one frame rather than the full
            // path, whose ~1-2 s stalled playback
            if (log)
                Log("[preview] t=%d/%u %dx%d: no neighbouring frame -> unblurred", in_data->current_time,
                    in_data->time_scale, output->width, output->height);
            return PF_COPY(curW, output, NULL, NULL);
        }
        if (!fail && !nb.prev && !nb.next)
            fail = "no neighbouring frame";
        else if (!fail && !pBgra && !pArgb)
            fail = "unsupported pixel order";
        else if (!fail && !(peng = HybridEngine(in_data)))
            fail = "GPU engine unavailable";
        bool ok = false;
        if (!fail)
        {
            // motion between the frames is `gap` source frames' worth: the blur
            // scaled to match, centred on the exact output time
            const bool both = nb.prev && nb.next;
            const double gap = both ? 0.5 * (double)(nb.prevGap + nb.nextGap) : (double)(nb.prev ? nb.prevGap : nb.nextGap);
            oe::gpu::Settings gs;
            gs.halfWidth = oe::BlurHalfWidth(srcRate, timelineFps, params[OE_SRC_SHUTTER]->u.fs_d.value,
                                             params[OE_TARGET_SHUTTER]->u.fs_d.value) /
                           gap;
            gs.centerOffset = (pk - (double)pf.frame) / gap;
            gs.showVectors = view == OE_VIEW_VECTORS;
            gs.layered = true;
            oe::gpu::FlowSettings fs;
            fs.flowWidth = std::min(960, cur.cols);
            fs.preset = cv::DISOpticalFlow::PRESET_MEDIUM;
            fs.twoSided = both;
            const bool a8 = pArgb && !outFloat;
            // (ids: the neighbour was this instance's frame a moment ago, so the
            // engine usually still has it prepared and it isn't uploaded again)
            auto hostOf = [&](const cv::Mat& m, long long frame) {
                return oe::gpu::HostImage{m.data, m.step, m.cols, m.rows, a8, outFloat,
                                          FrameId(si.instanceId, frame, pf.rateMilli, kIdPlayback)};
            };
            const oe::gpu::HostImage hc = hostOf(cur, pf.frame);
            const oe::gpu::HostImage hp = nb.prev ? hostOf(*nb.prev, pf.frame - nb.prevGap) : oe::gpu::HostImage{};
            const oe::gpu::HostImage hn = nb.next ? hostOf(*nb.next, pf.frame + nb.nextGap) : oe::gpu::HostImage{};
            cv::Mat out = Wrap(output, outFloat);
            oe::gpu::Stats gst;
            std::string perr;
            const auto tC = Clock::now();
            ok = peng->ProcessGpuFlow(nb.prev ? &hp : nullptr, hc, nb.next ? &hn : nullptr, fs, out.data, out.step, gs,
                                      &gst, &perr);
            if (log)
            {
                const auto tEnd = Clock::now();
                Log("[preview] render t=%d/%u %dx%d downsample %d/%d quality %d | neighbours prev %lld next %lld source "
                    "frames, timing %+.2f (copy %.1fms, lookup %.1fms) | compute=%.1fms (wait %.1f, device %.1f, upload %.1f, "
                    "gpu %.1f of which motion %.1f, download %.1f, %d kept) total=%.1fms%s%s",
                    in_data->current_time, in_data->time_scale, output->width, output->height,
                    (int)in_data->downsample_x.num, (int)in_data->downsample_x.den, (int)in_data->quality,
                    nb.prev ? nb.prevGap : 0LL, nb.next ? nb.nextGap : 0LL, gs.centerOffset * gap, copyMs,
                    findMs - copyMs,
                    std::chrono::duration<double, std::milli>(tEnd - tC).count(), gst.lockMs, gst.acquireMs,
                    gst.uploadMs, gst.gpuMs, gst.flowMs, gst.downloadMs, gst.framesReused,
                    std::chrono::duration<double, std::milli>(tEnd - tStart).count(), ok ? "" : " FAILED: ",
                    perr.c_str());
            }
        }
        else if (log)
            Log("[preview] t=%d/%u %dx%d: %s -> full path", in_data->current_time, in_data->time_scale,
                output->width, output->height, fail);
        if (ok)
            return PF_Err_NONE;
    }

    // Checked-out frames (all checked in at the end).
    struct Fetched
    {
        PF_ParamDef def;
        bool ok = false;
        unsigned fc = 0;
        cv::Mat m;
        unsigned long long id = 0; // for the GPU engine (see FrameId)
    };
    Fetched pool[6]; // A, B, an anchor probe, and the frames before A / after B (High; Normal on the GPU)
    int nPool = 0;
    double fetchMs = 0;
    auto fetch = [&](long long t) -> Fetched* {
        Fetched* f = &pool[nPool++];
        AEFX_CLR_STRUCT(f->def);
        const auto tf = Clock::now();
        const PF_Err e = PF_CHECKOUT_PARAM(in_data, OE_INPUT, (A_long)t, (A_long)dt, (A_u_long)S, &f->def);
        fetchMs += std::chrono::duration<double, std::milli>(Clock::now() - tf).count();
        f->ok = !e && Valid(&f->def.u.ld) && SameSize(&f->def.u.ld, curW);
        // exact timing asks a quarter frame into the source frame it wants, so
        // the time names the frame (the other plan asks on frame boundaries)
        if (pairPlan)
            f->id = FrameId(si.instanceId, (long long)std::floor((double)t * clipRate / (double)S),
                            std::llround(clipRate * 1000.0), kIdFetched);
        if (f->ok)
        {
            // never throws: every checkout is checked in at the end of Render,
            // which an exception from here (a conversion running out of
            // memory) would skip. The frame then counts as missing.
            try
            {
                const oe::ChannelOrder o = PixelOrder(in_data, &f->def.u.ld, &f->fc);
                f->m = Conform(Wrap(&f->def.u.ld, IsFloatFormat(f->fc)), o, order, outFloat);
            }
            catch (const std::exception& ex)
            {
                Log("error converting a fetched frame: %s", ex.what());
                f->m = cv::Mat();
                f->ok = false;
            }
        }
        return f;
    };
    const auto tFetch0 = Clock::now();
    Fetched* fA = fetch(t1);
    const double fetch1Ms = std::chrono::duration<double, std::milli>(Clock::now() - tFetch0).count();
    Fetched* fB = fetch(t2);
    const double fetch2Ms = fetchMs - fetch1Ms;

    // Anchor exact timing on Premiere's own frame (see FrameOffset).
    const char* anchor = "";
    if (pairPlan && onSourceFrame && fA->ok && fB->ok && si.instanceId >= 0 &&
        offs.unexplained < kMaxUnexplained && SampledDiff(cur, fA->m) >= kSameFrame)
    {
        if (SampledDiff(cur, fB->m) < kSameFrame) // Premiere is one frame later: A := B, fetch a new B
        {
            fA = fB;
            fB = fetch(at(2.0 - phase + 0.25 + offs.k));
            offs.k += 1;
            offs.unexplained = 0;
            anchor = " anchor:+1";
        }
        else
        {
            Fetched* fP = fetch(at(-1.0 - phase + 0.25 + offs.k));
            if (fP->ok && SampledDiff(cur, fP->m) < kSameFrame) // one frame earlier: B := A, A := previous
            {
                fB = fA;
                fA = fP;
                offs.k -= 1;
                offs.unexplained = 0;
                anchor = " anchor:-1";
            }
            else
            {
                ++offs.unexplained;
                anchor = " anchor:unexplained";
            }
        }
        if (offs.k < -2 || offs.k > 2) // never drift far: start over
            offs = FrameOffset{};
        SetFrameOffset(si.instanceId, offs);
    }
    const bool have1 = fA->ok, have2 = fB->ok;
    const cv::Mat& m1 = fA->m;
    const cv::Mat& m2 = fB->m;
    const unsigned fc1 = fA->fc;
    cv::Mat out = Wrap(output, outFloat);
    char fmts[48];
    auto cc = [](unsigned f, int i) { return f ? (char)(f >> (8 * i)) : '?'; };
    snprintf(fmts, sizeof(fmts), "out=%c%c%c%c in=%c%c%c%c d1=%c%c%c%c", cc(fourcc, 0), cc(fourcc, 1), cc(fourcc, 2),
             cc(fourcc, 3), cc(fcIn, 0), cc(fcIn, 1), cc(fcIn, 2), cc(fcIn, 3), cc(fc1, 0), cc(fc1, 1), cc(fc1, 2),
             cc(fc1, 3));

    const double srcShutter = params[OE_SRC_SHUTTER]->u.fs_d.value;
    const double tgtShutter = params[OE_TARGET_SHUTTER]->u.fs_d.value;
    const double hw = oe::BlurHalfWidth(srcRate, timelineFps, srcShutter, tgtShutter);
    const int q = params[OE_QUALITY]->u.pd.value;
    const bool vectors = view == OE_VIEW_VECTORS;

    // Normal: DIS motion (copes with fine repeating patterns; MEDIUM preset,
    // ~10 ms per UHD frame on the GPU, 41 ms/pair on the CPU) and the blur on
    // the GPU when there is one, else CPU. High: the shutter from RIFE
    // in-between frames on the GPU (rife/RifeShutter.h); it falls back to
    // Normal without RIFE or a GPU engine.
    constexpr int disPreset = cv::DISOpticalFlow::PRESET_MEDIUM;
    constexpr int kFlowWidth = 960; // motion analysis width
    oe::gpu::Engine* eng = nullptr;
    const bool bgra = order.b == 0 && order.g == 1 && order.r == 2;
    const bool argb = order.a == 0 && order.r == 1 && order.g == 2 && order.b == 3;
    const char* why = "";
    if (forceCpu)
        why = "Force CPU";
    else if (!bgra && !argb)
        why = "unsupported pixel order";
    else if (!(eng = HybridEngine(in_data)))
        why = "GPU engine unavailable";

    const auto tCompute0 = Clock::now();
    const double fetchFirstMs = fetchMs; // A, B and the anchor probe; the frames before A / after B come later
    double disMs = 0;     // CPU motion estimation time (hybrid path)
    double gpuFlowMs = 0; // GPU motion estimation time (gpu path)
    int gpuKept = 0;      // frames the GPU engine still had prepared (not uploaded)
    const char* path = eng ? "hybrid" : "cpu";
    std::string gerr;
    bool done = false;
    const bool pair = pairPlan && have1 && have2;
    oe::rife::ShutterStats rstats;
    int rifeSamples = 0, rifePixels = 0;
    const char* rifeVia = "";
    // Exact timing: the frame before A and the one after B, for High's
    // shutter and Normal's two-sided motion; fetched once, when first needed.
    const Fetched* fPrevA = nullptr;
    const Fetched* fNextB = nullptr;
    auto prevA = [&]() -> const cv::Mat* {
        if (!fPrevA)
            fPrevA = fetch(at(-1.0 - phase + 0.25 + offs.k));
        return fPrevA->ok ? &fPrevA->m : nullptr;
    };
    auto nextB = [&]() -> const cv::Mat* {
        if (!fNextB)
            fNextB = fetch(at(2.0 - phase + 0.25 + offs.k));
        return fNextB->ok ? &fNextB->m : nullptr;
    };
    // Shot changes inside the clip (see oe::FindCuts): when A and B belong to
    // different shots the nearer one is rendered alone, with the motion of
    // its own shot; a frame before A / after B from another shot is left out.
    oe::Cuts cuts;
    try
    {
        if (q >= OE_QUALITY_HIGH && eng && have2)
        {
            oe::rife::Engine* rife = nullptr;
            bool viaTrt = false; // through TensorRT for RTX ("High engine")
#if defined(_WIN32) && defined(OE_TRT)
            if (params[OE_RIFE_ENGINE]->u.pd.value != OE_RIFE_ENGINE_STANDARD)
                viaTrt = (rife = TrtRife()) != nullptr;
#endif
            if (!rife)
                rife = RifeEngine();
            if (rife)
            {
                oe::rife::ShutterFrames sf;
                double t = 0;
                if (pair) // exact timing: the output time lies `phase` of the way from A to B
                {
                    sf.A = &m1;
                    sf.B = &m2;
                    t = phase;
                    if (oe::rife::NeedsPrev(t, hw))
                        sf.P = prevA();
                    if (oe::rife::NeedsNext(t, hw))
                        sf.N = nextB();
                    cuts = oe::FindCuts(sf.P, m1, m2, sf.N);
                    if (cuts.pa)
                        sf.P = nullptr; // hold A rather than reach into the shot before
                    if (cuts.bn)
                        sf.N = nullptr;
                }
                else // Premiere's frame with its neighbours
                {
                    sf.A = &cur;
                    sf.B = &m2;
                    if (have1)
                        sf.P = &m1;
                }
                // samples / analysis size from Advanced (defaults 6 / 1080p: see OneEightyParams.h)
                rifeSamples = std::clamp((int)std::lround(params[OE_RIFE_SAMPLES]->u.fs_d.value),
                                         OE_RIFE_SAMPLES_MIN, OE_RIFE_SAMPLES_MAX);
                rifePixels = oe::RifeMaxPixels(params[OE_RIFE_SIZE]->u.pd.value);
                const int perPass = std::clamp((int)params[OE_RIFE_PASSES]->u.pd.value, 1, (int)OE_RIFE_PASSES_COUNT);
                if (!cuts.ab) // (two shots: nothing to interpolate between; rendered as Normal below)
                {
                    done = oe::rife::RenderShutter(*rife, *eng, sf, order, argb && !outFloat, t, hw, rifeSamples,
                                                   rifePixels, vectors, out.data, out.step, &rstats, &gerr, perPass);
#if defined(_WIN32) && defined(OE_TRT)
                    if (viaTrt)
                    {
                        TrtRifeResult(rife, done, gerr);
                        if (!done)
                        {
                            // TensorRT failed (noted; not tried again this session):
                            // this same frame through the standard engine, so no
                            // frame of a High render ever comes out as Normal for it
                            viaTrt = false;
                            if (oe::rife::Engine* standard = RifeEngine())
                            {
                                gerr.clear();
                                rstats = oe::rife::ShutterStats();
                                done = oe::rife::RenderShutter(*standard, *eng, sf, order, argb && !outFloat, t, hw,
                                                               rifeSamples, rifePixels, vectors, out.data, out.step,
                                                               &rstats, &gerr, perPass);
                            }
                        }
                    }
#endif
                    path = done ? "rife" : "hybrid (rife failed)";
                    rifeVia = viaTrt ? "TensorRT" : "ncnn";
                }
            }
            else
                path = "hybrid (no RIFE)";
        }
        if (eng && !done)
        {
            oe::gpu::Settings gs;
            gs.halfWidth = hw;
            gs.showVectors = vectors;
            const bool a8 = argb && !outFloat;
            const oe::gpu::HostImage hc{cur.data, cur.step, cur.cols, cur.rows, a8, outFloat};
            const oe::gpu::HostImage h1{m1.data, m1.step, m1.cols, m1.rows, a8, outFloat, fA->id};
            const oe::gpu::HostImage h2{m2.data, m2.step, m2.cols, m2.rows, a8, outFloat, fB->id};
            oe::gpu::Stats gst;
            // Motion on the GPU first (same DIS + edge clean-up, ~8x faster than the CPU
            // offline and free of CPU contention in Premiere); CPU DIS if it fails.
            // Normal on the GPU: motion from both neighbouring frames and the
            // layered blur (fast objects streak past their outline without
            // smearing the background they are about to cover).
            oe::gpu::FlowSettings fs;
            fs.flowWidth = kFlowWidth;
            fs.preset = disPreset;
            fs.twoSided = true;
            gs.layered = true;
            std::string ferr;
            if (pair)
            {
                const cv::Mat* mp = prevA();
                const cv::Mat* mn = phase > 1e-3 ? nextB() : nullptr; // B is only blurred between frames
                cuts = oe::FindCuts(mp, m1, m2, mn);
                if (cuts.pa)
                    mp = nullptr;
                if (cuts.bn)
                    mn = nullptr;
                const oe::gpu::HostImage hp =
                    mp ? oe::gpu::HostImage{mp->data, mp->step, mp->cols, mp->rows, a8, outFloat, fPrevA->id}
                       : oe::gpu::HostImage{};
                const oe::gpu::HostImage hn =
                    mn ? oe::gpu::HostImage{mn->data, mn->step, mn->cols, mn->rows, a8, outFloat, fNextB->id}
                       : oe::gpu::HostImage{};
                if (cuts.ab)
                {
                    const bool useA = phase < 0.5;
                    oe::gpu::FlowSettings fs1 = fs;
                    fs1.twoSided = false;
                    if (useA ? mp != nullptr : mn != nullptr)
                        done = eng->ProcessGpuFlow(useA ? &hp : nullptr, useA ? h1 : h2, useA ? nullptr : &hn, fs1,
                                                   out.data, out.step, gs, &gst, &ferr);
                    else // no frame of its own shot next to it: as it is
                    {
                        (useA ? m1 : m2).copyTo(out);
                        done = true;
                    }
                }
                else
                    done = eng->ProcessPairGpuFlow(mp ? &hp : nullptr, h1, h2, mn ? &hn : nullptr, phase, fs, out.data,
                                                   out.step, gs, &gst, &ferr);
            }
            else if (have1 || have2)
                done = eng->ProcessGpuFlow(have1 ? &h1 : nullptr, hc, have2 ? &h2 : nullptr, fs, out.data, out.step, gs,
                                           &gst, &ferr);
            gs.layered = false; // the CPU-motion fallbacks below: as before
            if (done)
            {
                gpuFlowMs = gst.flowMs;
                gpuKept = gst.framesReused;
                // "gpu" = motion and blur on the GPU (keeps a note of why RIFE wasn't used)
                path = std::strcmp(path, "hybrid (no RIFE)") == 0     ? "gpu (no RIFE)"
                       : std::strcmp(path, "hybrid (rife failed)") == 0 ? "gpu (rife failed)"
                                                                        : "gpu";
            }
            const auto tFlow0 = Clock::now();
            if (!done && pair && cuts.ab)
            {
                // two shots: the CPU path below renders the nearer frame alone
            }
            else if (!done && pair)
            {
                cv::Mat fa, fbBack;
                oe::EstimateFlowPair(m1, m2, order, kFlowWidth, fa, fbBack, disPreset); // A->B and B->A
                const cv::Mat fb = -fbBack;                                               // B's forward motion
                disMs = std::chrono::duration<double, std::milli>(Clock::now() - tFlow0).count();
                const oe::gpu::HostFlow hfa{fa.data, fa.step, fa.cols, fa.rows};
                const oe::gpu::HostFlow hfb{fb.data, fb.step, fb.cols, fb.rows};
                done = eng->ProcessPair(h1, h2, phase, hfa, hfb, out.data, out.step, gs, &gst, &gerr);
            }
            else if (!done)
            {
                cv::Mat v;
                int nv = 0;
                if (have2)
                {
                    v = oe::EstimateFlow(cur, m2, order, kFlowWidth, disPreset);
                    ++nv;
                }
                if (have1)
                {
                    const cv::Mat b = oe::EstimateFlow(cur, m1, order, kFlowWidth, disPreset);
                    v = v.empty() ? cv::Mat(-b) : cv::Mat(v - b);
                    ++nv;
                }
                disMs = std::chrono::duration<double, std::milli>(Clock::now() - tFlow0).count();
                if (nv == 2)
                    v *= 0.5;
                if (nv == 0)
                {
                    cur.copyTo(out);
                    done = true;
                }
                else
                {
                    const oe::gpu::HostFlow hv{v.data, v.step, v.cols, v.rows};
                    done = eng->Process(hc, hv, out.data, out.step, gs, &gst, &gerr);
                }
            }
            if (!done)
                path = "cpu (gpu error)";
            if (!ferr.empty()) // GPU motion failed (the CPU motion was used instead)
                gerr = "GPU motion: " + ferr + (gerr.empty() ? "" : "; " + gerr);
        }
        if (!done)
        {
            oe::BlurSettings bs;
            bs.halfWidth = hw;
            bs.flowWidth = kFlowWidth;
            bs.disPreset = disPreset;
            bs.showVectors = vectors;
            // as Normal on the GPU: two-sided motion, layered blur
            bs.twoSided = true;
            bs.layered = true;
            const cv::Mat* mp = pair ? prevA() : nullptr;
            const cv::Mat* mnCpu = pair && phase > 1e-3 ? nextB() : nullptr;
            const cv::Mat noFrame;
            if (pair)
            {
                cuts = oe::FindCuts(mp, m1, m2, mnCpu);
                if (cuts.pa)
                    mp = nullptr;
                if (cuts.bn)
                    mnCpu = nullptr;
            }
            if (pair && cuts.ab)
            {
                // two shots: the nearer frame alone, with the motion of its own shot
                if (phase < 0.5)
                    oe::FlowMotionBlur(mp ? *mp : noFrame, m1, noFrame, out, order, bs);
                else
                    oe::FlowMotionBlur(noFrame, m2, mnCpu ? *mnCpu : noFrame, out, order, bs);
            }
            else if (pair && !vectors && phase > 1e-3)
            {
                // two-frame interpolation on the CPU: A at +a, B at -(1-a), blended
                const cv::Mat* mn = mnCpu;
                cv::Mat outA(cur.size(), cur.type()), outB(cur.size(), cur.type());
                bs.centerOffset = phase;
                oe::FlowMotionBlur(mp ? *mp : noFrame, m1, m2, outA, order, bs);
                bs.centerOffset = phase - 1.0;
                oe::FlowMotionBlur(m1, m2, mn ? *mn : noFrame, outB, order, bs);
                cv::addWeighted(outA, 1.0 - phase, outB, phase, 0.0, out);
            }
            else if (pair)
                oe::FlowMotionBlur(mp ? *mp : noFrame, m1, m2, out, order, bs); // on a source frame: A
            else
                oe::FlowMotionBlur(m1, cur, m2, out, order, bs);
        }
    }
    catch (const cv::Exception& e)
    {
        Log("OpenCV error: %s", e.what());
        cur.copyTo(out);
    }
    catch (const std::exception& e)
    {
        Log("error: %s", e.what());
        cur.copyTo(out);
    }
    // (the frames before A / after B are fetched inside this stretch: their time counts as fetch)
    const double computeMs =
        std::chrono::duration<double, std::milli>(Clock::now() - tCompute0).count() - (fetchMs - fetchFirstMs);

    // Diagnostics (debug log only): how the fetched frames compare with
    // Premiere's own frame at this time (expect cur == A for a pair plan).
    char diag[160] = "";
    if (log && have1 && have2)
        snprintf(diag, sizeof(diag), " | offset %+d%s | diff cur-A=%.2f cur-B=%.2f A-B=%.2f%s", offs.k, anchor,
                 SampledDiff(cur, m1), SampledDiff(cur, m2), SampledDiff(m1, m2),
                 cuts.ab   ? " | cut between A and B: nearer frame alone"
                 : cuts.pa ? " | cut before A"
                 : cuts.bn ? " | cut after B"
                           : "");

    for (int i = 0; i < nPool; ++i)
        ERR2(PF_CHECKIN_PARAM(in_data, &pool[i].def));

    if (log)
    {
        const double totalMs = std::chrono::duration<double, std::milli>(Clock::now() - tStart).count();
        char extraInfo[200] = "";
        if (rstats.samples)
            snprintf(extraInfo, sizeof(extraInfo),
                     " | rife: %d samples (set %d) in %d passes from %d pair(s) at <=%.1f MP, RIFE %.0fms, warp %.1fms, via %s",
                     rstats.samples, rifeSamples, rstats.passes, rstats.pairs, rifePixels / 1e6, rstats.rifeMs,
                     rstats.gpuMs, rifeVia);
        Log("[%s] render%s%s%s forceCpu=%d t=%d/%u view=%d %dx%d ds=%d/%d quality=%d %s | srcFps=%.3f (%s) speed=%.2f timeline=%.3f "
            "(src frames/out %.2f; host orig=%.3f media=%.3f) | "
            "timing=%s p=%.3f a=%.3f d1:%s d2:%s | halfWidth=%.3f q=%d | fetch=%.1fms (d1 %.1fms, d2 %.1fms, %d frames) compute=%.1fms "
            "(cpu motion %.1fms, gpu motion %.1fms, %d kept) total=%.1fms%s%s%s%s",
            path, *why ? " (" : "", why, *why ? ")" : "", forceCpu ? 1 : 0, in_data->current_time, in_data->time_scale, view,
            output->width, output->height, (int)in_data->downsample_x.num, (int)in_data->downsample_x.den, (int)in_data->quality, fmts, si.fps, si.source, si.speed, timelineFps, srcRate / timelineFps,
            si.origFps, si.mediaFps, pair ? "exact-pair" : "nearest", p, pair ? phase : 0.0,
            have1 ? "ok" : "MISSING", have2 ? "ok" : "MISSING", hw, q, fetchMs, fetch1Ms, fetch2Ms, nPool,
            computeMs, disMs, gpuFlowMs, gpuKept, totalMs, extraInfo, diag, gerr.empty() ? "" : " gpu error: ", gerr.c_str());
    }
    return err ? err : err2;
}

} // namespace

namespace
{

// Shows update status in Effect Controls by renaming the "Advanced" group and
// the Updates button (PF_UpdateParamUI may change a parameter's name; allowed
// during PF_Cmd_UPDATE_PARAMS_UI and PF_Cmd_USER_CHANGED_PARAM).
std::atomic<int> gLabelLogCount{0};

void ApplyUpdateLabels(PF_InData* in_data, PF_ParamDef* params[])
{
    const oe::update::Status u = oe::update::Current();
    const bool avail = u.state == oe::update::State::Available;
    // Param names are capped at 31 characters (PF_MAX_EFFECT_PARAM_NAME_LEN): keep the version on the button label.
    const std::string group = avail ? "Advanced - update available" : "Advanced";
    const std::string button = avail ? "Update v" + u.latest + " available" : "Updates";

    const void* p = nullptr;
    if (!in_data->pica_basicP ||
        in_data->pica_basicP->AcquireSuite(kPFParamUtilsSuite, kPFParamUtilsSuiteVersion3, &p) != kSPNoError || !p)
    {
        if (gLabelLogCount.fetch_add(1) < 20)
            Log("[update] PF Param Utils Suite unavailable: can't rename controls");
        return;
    }
    const PF_ParamUtilsSuite3* pu = static_cast<const PF_ParamUtilsSuite3*>(p);
    const struct
    {
        int index;
        const std::string* name;
    } items[] = {{OE_ADV_START, &group}, {OE_UPDATE_BUTTON, &button}};
    for (const auto& it : items)
    {
        if (!params[it.index] || *it.name == params[it.index]->PF_DEF_NAME)
            continue;
        PF_ParamDef def = *params[it.index];
        PF_STRNNCPY(def.PF_DEF_NAME, it.name->c_str(), sizeof(def.PF_DEF_NAME));
        const PF_Err e = pu->PF_UpdateParamUI(in_data->effect_ref, it.index, &def);
        if (gLabelLogCount.fetch_add(1) < 20)
            Log("[update] rename param %d to '%s': %s (err %d)", it.index, it.name->c_str(), e ? "FAILED" : "ok", (int)e);
    }
    in_data->pica_basicP->ReleaseSuite(kPFParamUtilsSuite, kPFParamUtilsSuiteVersion3);
}

std::atomic<int> gUpdateUiCount{0};

PF_Err UpdateParamsUI(PF_InData* in_data, PF_OutData*, PF_ParamDef* params[])
{
    if (gUpdateUiCount.fetch_add(1) < 10)
        Log("[update] PF_Cmd_UPDATE_PARAMS_UI received");
    oe::update::MaybeCheckInBackground();
    ApplyUpdateLabels(in_data, params);
    return PF_Err_NONE;
}

PF_Err UserChangedParam(PF_InData* in_data, PF_OutData* out_data, PF_ParamDef* params[], void* extra)
{
    const PF_UserChangedParamExtra* ex = static_cast<const PF_UserChangedParamExtra*>(extra);
    if (!ex || ex->param_index != OE_UPDATE_BUTTON)
        return PF_Err_NONE;
    const oe::update::Status u = oe::update::CheckNow(6000);
    const std::string cur = oe::update::CurrentVersion();
    // A normal system message box: Premiere's own effect message (PF_OutFlag_DISPLAY_ERROR_MESSAGE)
    // is styled as a red error, which reads wrong for "you're up to date".
    const char* title = "OneEighty Motion Blur";
    char msg[512];
    if (u.state == oe::update::State::Available)
    {
        snprintf(msg, sizeof(msg),
                 "OneEighty Motion Blur v%s is available (you have v%s).\n\nOpen the download page?", u.latest.c_str(),
                 cur.c_str());
        if (oe::platform::AskYesNo(title, msg))
            oe::platform::OpenUrl(u.pageUrl);
    }
    else if (u.state == oe::update::State::UpToDate)
    {
        snprintf(msg, sizeof(msg), "OneEighty Motion Blur v%s is up to date.", cur.c_str());
        oe::platform::ShowMessage(title, msg, false);
    }
    else
    {
        snprintf(msg, sizeof(msg), "Couldn't check for updates (%s).\n\nReleases: github.com/thinkvp/OneEighty/releases",
                 u.error.c_str());
        oe::platform::ShowMessage(title, msg, true);
    }
    ApplyUpdateLabels(in_data, params);
    return PF_Err_NONE;
}

} // namespace

extern "C" DllExport PF_Err PluginDataEntryFunction2(PF_PluginDataPtr inPtr, PF_PluginDataCB2 inPluginDataCallBackPtr,
                                                     SPBasicSuite* inSPBasicSuitePtr, const char* inHostName,
                                                     const char* inHostVersion)
{
    PF_Err result = PF_Err_INVALID_CALLBACK; // the macro below assigns to `result`
    result = PF_REGISTER_EFFECT_EXT2(inPtr, inPluginDataCallBackPtr, OE_NAME, OE_MATCH_NAME, OE_CATEGORY,
                                     AE_RESERVED_INFO, "EffectMain", "https://github.com/thinkvp/OneEighty");
    return result;
}

PF_Err EffectMain(PF_Cmd cmd, PF_InData* in_data, PF_OutData* out_data, PF_ParamDef* params[], PF_LayerDef* output,
                  void* extra)
{
    PF_Err err = PF_Err_NONE;
    try
    {
        switch (cmd)
        {
        case PF_Cmd_ABOUT: err = About(in_data, out_data, params, output); break;
        case PF_Cmd_GLOBAL_SETUP: err = GlobalSetup(in_data, out_data, params, output); break;
        case PF_Cmd_GLOBAL_SETDOWN: StopPreviewJanitor(); break;
        case PF_Cmd_PARAMS_SETUP: err = ParamsSetup(in_data, out_data, params, output); break;
        case PF_Cmd_RENDER: err = Render(in_data, out_data, params, output); break;
        case PF_Cmd_UPDATE_PARAMS_UI: err = UpdateParamsUI(in_data, out_data, params); break;
        case PF_Cmd_USER_CHANGED_PARAM: err = UserChangedParam(in_data, out_data, params, extra); break;
        default: break;
        }
    }
    catch (PF_Err& thrown)
    {
        err = thrown; // never throw into the host
    }
    catch (...)
    {
        err = PF_Err_INTERNAL_STRUCT_DAMAGED;
    }
    return err;
}
