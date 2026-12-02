// Offline harness for the plugin's GPU path: raw BGRA8 frames in, raw BGRA8
// frames out. Motion from OpenCV DIS on the CPU, blur on the GPU, exactly as
// the effect does it inside Premiere.
//   oe_gpu_offline in.bgra W H srcFps outFps out.bgra [mipThreshold]
// Environment:
//   OE_EXACT=0     exact frame timing off: Premiere's frame round(k*r) plus its
//                  neighbours (default: on, two-frame interpolation)
//   OE_QUALITY=high  Quality High: shutter from RIFE in-between frames
//                  (model: OE_RIFE_MODEL or rife-v4.6 next to this exe);
//                  default: Normal (DIS MEDIUM motion)
//   OE_DIS=fast    DIS FAST preset instead of MEDIUM (experiments)
//   OE_SAMPLES=n   High: samples per output frame (default 6, as the effect)
//   OE_PER_PASS=n  High: n neighbouring samples share one RIFE pass (the
//                  effect's "High RIFE passes"; default 2, as the effect;
//                  1 = a pass per sample, as up to v0.11)
//   OE_RIFE_TRT=path  High (built in only with the TensorRT for RTX SDK under
//                  deps\tensorrt-rtx): run RIFE through TensorRT for RTX, as
//                  the effect's "High engine" default does, instead of ncnn.
//                  path: the prebuilt engine (build\tensorrt-rtx\
//                  rife46_fields_fp16.engine) or a reworked model (.onnx);
//                  TensorRT's DLLs are taken from that file's folder
//   OE_RIFE_PIXELS=n  High: RIFE analysis size limit in pixels (default 2100000)
//   OE_FLOAT=1     run as 32-bit float (Premiere 32-bit); 2 = input x1.5 to
//                  check values above 1.0 pass through unclipped
//   OE_ARGB=1      feed ARGB bytes instead of BGRA (After Effects order)
//   OE_VIEW=1      motion-vector view
//   OE_EDGEFIX=0   skip the motion-boundary clean-up (RefineFlowEdges)
//   OE_GPUFLOW=1   Normal: motion estimated on the GPU (FlowSettings)
//                  instead of OpenCV DIS on the CPU; two-sided motion and
//                  the layered blur, as the effect
//   OE_LAYERED=0   (with OE_GPUFLOW=1) Normal as before v1.0: one-sided
//                  motion, each pixel averaged along its own motion only
//   OE_FAST=1      the effect's fast playback: Premiere's frame and the nearer
//                  neighbouring output frame's, one-sided motion over that gap
//                  (no in-between source frames); 2 = both neighbouring
//                  output frames, two-sided
//   OE_SRC_SHUTTER=deg  source shutter angle (default 180; target is always 180)
//   OE_BOTTOMUP=1  frames and output with rows bottom-up in memory (negative
//                  row bytes, as Premiere hands some footage); must match a
//                  normal run byte for byte
//   OE_CUTS=0      no shot-change handling (default: as the effect, see
//                  oe::FindCuts: across a cut the nearer frame alone)
//   OE_IDS=0       frames without ids: every frame is uploaded in every call
//                  (default: each source frame carries its number as id, so
//                  the engine reuses motion-only frames it has prepared; the
//                  output must be the same either way)
//   OE_STACK_KB=n  (macOS) run everything on a thread with an n KB stack;
//                  512 = Premiere's render threads (see LargeStack.h)
#include "../LargeStack.h"
#include "../MotionBlur.h"
#include "../gpu/GpuMotionBlur.h"
#include "../rife/RifeShutter.h"
#ifdef OE_TRT
    #include "../rife/RifeTrt.h"
#endif

#include <opencv2/video/tracking.hpp> // DIS presets

#include <algorithm>
#include <chrono>
#include <memory>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace
{
std::string EnvStr(const char* name)
{
#ifdef _WIN32
    char v[1024] = {0};
    size_t len = 0;
    getenv_s(&len, v, sizeof(v), name);
    return v;
#else
    const char* v = std::getenv(name);
    return v ? v : "";
#endif
}

char Env(const char* name)
{
    const std::string v = EnvStr(name);
    return v.empty() ? 0 : v[0];
}

FILE* Open(const char* path, const char* mode)
{
#ifdef _WIN32
    FILE* f = nullptr;
    return fopen_s(&f, path, mode) == 0 ? f : nullptr;
#else
    return std::fopen(path, mode);
#endif
}

std::wstring ModelDirFromEnv()
{
#ifdef _WIN32
    wchar_t model[260] = {0};
    size_t len = 0;
    _wgetenv_s(&len, model, 260, L"OE_RIFE_MODEL");
    return model;
#else
    const std::string m = EnvStr("OE_RIFE_MODEL");
    return std::wstring(m.begin(), m.end());
#endif
}

// B,G,R,A <-> A,R,G,B (reversing the channel order works both ways)
void ReverseChannels(cv::Mat& m)
{
    const int pairs[] = {0, 3, 1, 2, 2, 1, 3, 0};
    cv::Mat d(m.size(), m.type());
    cv::mixChannels(&m, 1, &d, 1, pairs, 4);
    m = d;
}
} // namespace

int Run(int argc, char** argv);

int main(int argc, char** argv)
{
    const std::string kb = EnvStr("OE_STACK_KB");
    if (kb.empty())
        return Run(argc, argv);
    int rc = 1;
    oe::RunOnLargeStack([&] { rc = Run(argc, argv); }, (size_t)std::max(64, std::atoi(kb.c_str())) * 1024);
    return rc;
}

int Run(int argc, char** argv)
{
    if (argc < 7)
    {
        std::fprintf(stderr, "usage: oe_gpu_offline in.bgra W H srcFps outFps out.bgra [mipThreshold]\n");
        return 2;
    }
    const int W = std::atoi(argv[2]), H = std::atoi(argv[3]);
    const double srcFps = std::atof(argv[4]), outFps = std::atof(argv[5]);
    oe::gpu::Settings s;
    double srcShutter = 180.0;
    if (const std::string v = EnvStr("OE_SRC_SHUTTER"); !v.empty())
        srcShutter = std::clamp(std::atof(v.c_str()), 1.0, 360.0);
    s.halfWidth = oe::BlurHalfWidth(srcFps, outFps, srcShutter, 180.0);
    if (argc > 7)
        s.mipThreshold = std::atoi(argv[7]);
    s.showVectors = Env("OE_VIEW") == '1';
    const bool exact = Env("OE_EXACT") != '0';
    const int preset = Env("OE_DIS") == 'f' ? cv::DISOpticalFlow::PRESET_FAST : cv::DISOpticalFlow::PRESET_MEDIUM;
    const bool extra = Env("OE_QUALITY") == 'h'; // Quality High (RIFE)
    int nSamples = 6;
    if (const std::string v = EnvStr("OE_SAMPLES"); !v.empty())
        nSamples = std::max(1, std::atoi(v.c_str()));
    int perPass = 2;
    if (const std::string v = EnvStr("OE_PER_PASS"); !v.empty())
        perPass = std::max(1, std::atoi(v.c_str()));
    int passesTotal = 0, passFrames = 0;
    int rifePixels = 2100000;
    if (const std::string v = EnvStr("OE_RIFE_PIXELS"); !v.empty())
        rifePixels = std::max(4096, std::atoi(v.c_str()));
    const bool argb = Env("OE_ARGB") == '1';
    const bool edgeFix = Env("OE_EDGEFIX") != '0';
    const bool gpuFlow = Env("OE_GPUFLOW") == '1';
    const int fastMode = Env("OE_FAST") == '1' ? 1 : Env("OE_FAST") == '2' ? 2 : 0;
    oe::gpu::FlowSettings fs;
    fs.flowWidth = 960;
    fs.preset = preset;
    fs.refineEdges = edgeFix;
    const bool layered = gpuFlow && Env("OE_LAYERED") != '0';
    fs.twoSided = layered;
    s.layered = layered;
    const char fl = Env("OE_FLOAT");
    const bool useFloat = fl == '1' || fl == '2';
    const float gain = fl == '2' ? 1.5f : 1.0f;
    const oe::ChannelOrder order = argb && !useFloat ? oe::kARGB : oe::kBGRA;

    std::string err;
    auto eng = oe::gpu::Engine::Create(&err);
    if (!eng)
    {
        std::fprintf(stderr, "GPU engine: %s\n", err.c_str());
        return 1;
    }
    if (!eng->Describe().empty())
        std::printf("GPU engine: %s\n", eng->Describe().c_str());
    std::unique_ptr<oe::rife::Engine> rife;
    if (extra)
    {
        const std::wstring model = ModelDirFromEnv();
        const auto tr = std::chrono::steady_clock::now();
#ifdef OE_TRT
        if (const std::string trt = EnvStr("OE_RIFE_TRT"); !trt.empty())
        {
            rife = oe::rife::CreateTrt(trt, &err);
            if (rife)
                std::puts("RIFE through TensorRT for RTX");
        }
        else
#endif
            rife = oe::rife::Engine::Create(!model.empty() ? model : oe::rife::DefaultModelDir(), &err);
        if (!rife)
        {
            std::fprintf(stderr, "RIFE: %s\n", err.c_str());
            return 1;
        }
        std::printf("RIFE ready in %.0f ms\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count());
    }

    const size_t frameBytes = (size_t)W * H * 4;
    std::vector<cv::Mat> src;
    FILE* fi = Open(argv[1], "rb");
    if (!fi)
        return 1;
    for (;;)
    {
        cv::Mat m(H, W, CV_8UC4);
        if (std::fread(m.data, 1, frameBytes, fi) != frameBytes)
            break;
        if (useFloat)
            m.convertTo(m, CV_32FC4, gain / 255.0);
        else if (argb)
            ReverseChannels(m);
        src.push_back(m);
    }
    std::fclose(fi);
    std::printf("%zu source frames, halfWidth=%.4f, %s timing, %s, %s, %s motion\n", src.size(), s.halfWidth,
                exact ? "exact" : "nearest",
                extra ? "High (RIFE)" : preset == cv::DISOpticalFlow::PRESET_MEDIUM ? "Normal" : "Normal, DIS FAST",
                useFloat ? "float" : argb ? "8-bit ARGB" : "8-bit BGRA", extra ? "RIFE" : gpuFlow ? "GPU" : "CPU");

    FILE* fo = Open(argv[6], "wb");
    if (!fo)
        return 1;
    cv::Mat out(H, W, useFloat ? CV_32FC4 : CV_8UC4), out8(H, W, CV_8UC4);
    // OE_BOTTOMUP=1: frames and output whose rows run bottom-up in memory
    // (negative row bytes), as Premiere 26 hands them out with some footage;
    // the result must match a normal run byte for byte. (High: output only,
    // its frames go in as cv::Mat.)
    const bool bottomUp = Env("OE_BOTTOMUP") == '1';
    std::vector<cv::Mat> srcUp;
    if (bottomUp)
        for (const cv::Mat& m : src)
        {
            cv::Mat f;
            cv::flip(m, f, 0);
            srcUp.push_back(f);
        }
    cv::Mat outUp(out.size(), out.type());
    unsigned char* const outPtr = bottomUp ? outUp.data + (size_t)(H - 1) * outUp.step : out.data;
    const size_t outStep = bottomUp ? (size_t)(-(ptrdiff_t)outUp.step) : out.step;
    const bool ids = Env("OE_IDS") != '0';
    const bool cutGuard = Env("OE_CUTS") != '0';
    auto host = [&](const cv::Mat& m) {
        const unsigned long long id = ids ? (unsigned long long)(&m - src.data()) + 1 : 0;
        if (bottomUp)
        {
            const cv::Mat& f = srcUp[&m - src.data()];
            return oe::gpu::HostImage{f.data + (size_t)(f.rows - 1) * f.step, (size_t)(-(ptrdiff_t)f.step), f.cols,
                                      f.rows, argb && !useFloat, useFloat, id};
        }
        return oe::gpu::HostImage{m.data, m.step, m.cols, m.rows, argb && !useFloat, useFloat, id};
    };
    int cutFrames = 0, cutSides = 0;
    // A and B are different shots: the nearer frame alone, with one-sided
    // motion from its own shot's neighbour (as the effect does it).
    auto renderCut = [&](long A, double a, oe::gpu::Stats* st, std::string* e) {
        const bool useA = a < 0.5;
        const long c = useA ? A : A + 1, nb = useA ? A - 1 : A + 2;
        oe::gpu::FlowSettings f1 = fs;
        f1.twoSided = false;
        oe::gpu::Settings s1 = s;
        s1.layered = true;
        ++cutFrames;
        if (nb < 0 || nb >= (long)src.size())
        {
            (bottomUp ? srcUp[c] : src[c]).copyTo(bottomUp ? outUp : out);
            return true;
        }
        const oe::gpu::HostImage hc = host(src[c]), hnb = host(src[nb]);
        return eng->ProcessGpuFlow(useA ? &hnb : nullptr, hc, useA ? nullptr : &hnb, f1, outPtr, outStep, s1, st, e);
    };
    const double r = srcFps / outFps;
    double disMs = 0, gpuMs = 0, outMax = 0, above1 = 0, comps = 0, wallMs = 0;
    int k = 0, timed = 0, reused = 0;
    for (;; ++k)
    {
        oe::gpu::Stats st;
        bool ok;
        const auto t0 = std::chrono::steady_clock::now();
        double tFlow = 0;
        if (fastMode)
        {
            // the effect's fast playback: Premiere's frame round(k*r) and the
            // nearer neighbouring output frame's (the previous one on a tie),
            // motion over that gap, the blur scaled to it and centred on the
            // exact output time. OE_FAST=2: both neighbours, two-sided (gap
            // averaged).
            const long i = std::lround(k * r);
            if (i >= (long)src.size())
                break;
            const long ip = k > 0 ? std::lround((k - 1) * r) : -1;
            const long in = std::lround((k + 1) * r) < (long)src.size() ? std::lround((k + 1) * r) : -1;
            oe::gpu::Settings fsS = s;
            oe::gpu::FlowSettings fsF = fs;
            fsF.twoSided = false;
            fsS.layered = true;
            const oe::gpu::HostImage hp = ip >= 0 ? host(src[ip]) : oe::gpu::HostImage{};
            const oe::gpu::HostImage hn = in >= 0 ? host(src[in]) : oe::gpu::HostImage{};
            bool usePrev = ip >= 0, useNext = in >= 0;
            if (fastMode == 1 && usePrev && useNext)
                (in - i < i - ip ? usePrev : useNext) = false;
            double gap = 0;
            if (usePrev && useNext)
            {
                gap = 0.5 * (double)(in - ip);
                fsF.twoSided = true;
            }
            else
                gap = usePrev ? (double)(i - ip) : (double)(in - i);
            fsS.halfWidth = s.halfWidth / std::max(gap, 1e-6);
            fsS.centerOffset = (k * r - (double)i) / std::max(gap, 1e-6);
            ok = eng->ProcessGpuFlow(usePrev ? &hp : nullptr, host(src[i]), useNext ? &hn : nullptr, fsF, outPtr,
                                     outStep, fsS, &st, &err);
            tFlow = st.flowMs;
            st.gpuMs -= st.flowMs;
        }
        else if (extra)
        {
            // frame A and the output time t relative to it, as the effect does
            const long A = exact ? (long)std::floor(k * r + 1e-9) : std::lround(k * r);
            const double t = exact ? k * r - (double)A : 0.0;
            if (A + 1 >= (long)src.size())
                break;
            oe::rife::ShutterFrames f;
            f.A = &src[A];
            f.B = &src[A + 1];
            if (A > 0 && oe::rife::NeedsPrev(t, s.halfWidth))
                f.P = &src[A - 1];
            if (A + 2 < (long)src.size() && oe::rife::NeedsNext(t, s.halfWidth))
                f.N = &src[A + 2];
            oe::Cuts cuts;
            if (cutGuard)
                cuts = oe::FindCuts(f.P, *f.A, *f.B, f.N);
            if (cuts.pa)
                f.P = nullptr;
            if (cuts.bn)
                f.N = nullptr;
            cutSides += (cuts.pa ? 1 : 0) + (cuts.bn ? 1 : 0);
            oe::rife::ShutterStats rs;
            if (cuts.ab)
                ok = renderCut(A, t, &st, &err);
            else
            {
                ok = oe::rife::RenderShutter(*rife, *eng, f, order, argb && !useFloat, t, s.halfWidth, nSamples,
                                             rifePixels, s.showVectors, outPtr, outStep, &rs, &err, perPass);
                passesTotal += rs.passes;
                ++passFrames;
            }
            tFlow = rs.rifeMs;
            st.gpuMs = rs.gpuMs;
        }
        else if (exact && gpuFlow)
        {
            const long A = (long)std::floor(k * r + 1e-9);
            if (A + 1 >= (long)src.size())
                break;
            const double a = k * r - (double)A;
            bool hasP = A > 0, hasN = A + 2 < (long)src.size();
            oe::Cuts cuts;
            if (cutGuard) // with the frames the effect has at this point: N only between source frames
                cuts = oe::FindCuts(hasP ? &src[A - 1] : nullptr, src[A], src[A + 1],
                                    hasN && a > 1e-3 ? &src[A + 2] : nullptr);
            if (cuts.pa)
                hasP = false;
            if (cuts.bn)
                hasN = false;
            cutSides += (cuts.pa ? 1 : 0) + (cuts.bn ? 1 : 0);
            const oe::gpu::HostImage hp = hasP ? host(src[A - 1]) : oe::gpu::HostImage{};
            const oe::gpu::HostImage hn = hasN ? host(src[A + 2]) : oe::gpu::HostImage{};
            if (cuts.ab)
                ok = renderCut(A, a, &st, &err);
            else
                ok = eng->ProcessPairGpuFlow(hasP ? &hp : nullptr, host(src[A]), host(src[A + 1]),
                                             hasN ? &hn : nullptr, a, fs, outPtr, outStep, s, &st, &err);
            tFlow = st.flowMs;
            st.gpuMs -= st.flowMs;
        }
        else if (gpuFlow)
        {
            const long i = std::lround(k * r);
            if (i >= (long)src.size())
                break;
            const bool hasPrev = i > 0, hasNext = i + 1 < (long)src.size();
            const oe::gpu::HostImage hp = hasPrev ? host(src[i - 1]) : oe::gpu::HostImage{};
            const oe::gpu::HostImage hn = hasNext ? host(src[i + 1]) : oe::gpu::HostImage{};
            ok = eng->ProcessGpuFlow(hasPrev ? &hp : nullptr, host(src[i]), hasNext ? &hn : nullptr, fs, outPtr,
                                     outStep, s, &st, &err);
            tFlow = st.flowMs;
            st.gpuMs -= st.flowMs;
        }
        else if (exact)
        {
            const long A = (long)std::floor(k * r + 1e-9);
            if (A + 1 >= (long)src.size())
                break;
            cv::Mat fa, fbBack;
            oe::EstimateFlowPair(src[A], src[A + 1], order, 960, fa, fbBack, preset, edgeFix);
            const cv::Mat fb = -fbBack;
            tFlow = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ok = eng->ProcessPair(host(src[A]), host(src[A + 1]), k * r - (double)A,
                                  {fa.data, fa.step, fa.cols, fa.rows}, {fb.data, fb.step, fb.cols, fb.rows}, outPtr,
                                  outStep, s, &st, &err);
        }
        else
        {
            const long i = std::lround(k * r);
            if (i >= (long)src.size())
                break;
            cv::Mat v;
            int nv = 0;
            if (i + 1 < (long)src.size())
            {
                v = oe::EstimateFlow(src[i], src[i + 1], order, 960, preset, edgeFix);
                ++nv;
            }
            if (i > 0)
            {
                const cv::Mat b = oe::EstimateFlow(src[i], src[i - 1], order, 960, preset, edgeFix);
                v = v.empty() ? cv::Mat(-b) : cv::Mat(v - b);
                ++nv;
            }
            if (nv == 2)
                v *= 0.5;
            tFlow = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ok = eng->Process(host(src[i]), {v.data, v.step, v.cols, v.rows}, outPtr, outStep, s, &st, &err);
        }
        if (!ok)
        {
            std::fprintf(stderr, "frame %d: %s\n", k, err.c_str());
            return 1;
        }
        if (bottomUp)
            cv::flip(outUp, out, 0);
        if (k > 0) // the first frame includes one-off setup
        {
            disMs += tFlow;
            gpuMs += st.gpuMs;
            wallMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            reused += st.framesReused;
            ++timed;
        }
        if (useFloat)
        {
            double mn, mx;
            cv::minMaxLoc(out.reshape(1), &mn, &mx);
            outMax = std::max(outMax, mx);
            above1 += cv::countNonZero(out.reshape(1) > 1.0);
            comps += (double)W * H * 4;
            out.convertTo(out8, CV_8UC4, 255.0 / gain);
        }
        else
        {
            out.copyTo(out8);
            if (argb)
                ReverseChannels(out8);
        }
        std::fwrite(out8.data, 1, frameBytes, fo);
    }
    std::fclose(fo);
    if (useFloat)
        std::printf("float output: max value %.3f, %.2f%% of components above 1.0 (input gain %.1f)\n", outMax,
                    100.0 * above1 / std::max(1.0, comps), gain);
    if (rife && !rife->Describe().empty())
        std::puts(rife->Describe().c_str());
    if (passFrames)
    {
        std::printf("High: %d samples, %.2f RIFE passes per frame", nSamples, (double)passesTotal / passFrames);
        std::fputc(10, stdout);
    }
    if (cutFrames || cutSides)
        std::printf("shot changes: %d output frames from the nearer frame alone, %d neighbours left out of the motion\n",
                    cutFrames, cutSides);
    if (timed)
        std::printf("wrote %d frames; avg DIS motion %.1f ms, GPU blur %.2f ms, whole call %.1f ms per frame; "
                    "%.2f frames per call not uploaded\n",
                    k, disMs / timed, gpuMs / timed, wallMs / timed, (double)reused / timed);
    return 0;
}
