#ifdef _WIN32
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <dlfcn.h>
#endif

#include "RifeFlow.h"

// ncnn: vcpkg ncnn[vulkan] on Windows; on macOS built by deps/setup_deps_mac.sh
// with its own Vulkan loader (NCNN_SIMPLEVK), pointed at the bundled MoltenVK
#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <net.h>
#include <pipeline.h>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>

namespace oe::rife
{
namespace
{

FILE* OpenRead(const std::filesystem::path& p)
{
#ifdef _WIN32
    FILE* f = nullptr;
    return _wfopen_s(&f, p.c_str(), L"rb") == 0 ? f : nullptr;
#else
    return std::fopen(p.c_str(), "rb");
#endif
}

#ifdef __APPLE__
// Folder of the binary this code is linked into (the plugin's Contents/MacOS,
// or an offline tool's folder).
std::filesystem::path ModuleDir()
{
    Dl_info info = {};
    if (dladdr(reinterpret_cast<const void*>(&ModuleDir), &info) && info.dli_fname)
        return std::filesystem::path(info.dli_fname).parent_path();
    return {};
}

// The Vulkan driver for ncnn: MoltenVK (Vulkan on Metal) shipped in the plugin
// bundle (Contents/Frameworks) or next to an offline tool; OE_VULKAN_DRIVER
// overrides. Empty: ncnn tries the system's libvulkan.dylib.
std::string VulkanDriverPath()
{
    if (const char* env = std::getenv("OE_VULKAN_DRIVER"); env && env[0])
        return env;
    const std::filesystem::path dir = ModuleDir();
    for (const auto& p : {dir / ".." / "Frameworks" / "libMoltenVK.dylib", dir / "libMoltenVK.dylib"})
    {
        std::error_code ec;
        if (std::filesystem::exists(p, ec))
            return std::filesystem::weakly_canonical(p, ec).string();
    }
    return {};
}
#endif

#include "RifeWarpShaders.inl"

// RIFE's custom "rife.Warp" layer (backward warp with bilinear sampling),
// adapted from rife-ncnn-vulkan's warp.cpp (MIT, Copyright (c) 2020 nihui).
class Warp : public ncnn::Layer
{
public:
    Warp() { support_vulkan = true; }

    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!vkdev)
            return 0;
        const std::vector<ncnn::vk_specialization_type> spec;
        pipeline_ = Make(kWarpComp, spirv1_, mu1_, opt, spec);
        pipeline4_ = Make(kWarpPack4Comp, spirv4_, mu4_, opt, spec); // current ncnn packs GPU blobs by 1 or 4
        return 0;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipeline_;
        delete pipeline4_;
        pipeline_ = pipeline4_ = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::Mat>& bottom, std::vector<ncnn::Mat>& top, const ncnn::Option& opt) const override
    {
        const ncnn::Mat& image = bottom[0];
        const ncnn::Mat& flow = bottom[1];
        const int w = image.w, h = image.h, channels = image.c;
        ncnn::Mat& out = top[0];
        out.create(w, h, channels);
        if (out.empty())
            return -100;
        for (int q = 0; q < channels; q++)
        {
            float* o = out.channel(q);
            const ncnn::Mat img = image.channel(q);
            const float* fx = flow.channel(0);
            const float* fy = flow.channel(1);
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++, ++o, ++fx, ++fy)
                {
                    const float sx = x + *fx, sy = y + *fy;
                    int x0 = (int)std::floor(sx), y0 = (int)std::floor(sy);
                    int x1 = x0 + 1, y1 = y0 + 1;
                    x0 = std::clamp(x0, 0, w - 1);
                    y0 = std::clamp(y0, 0, h - 1);
                    x1 = std::clamp(x1, 0, w - 1);
                    y1 = std::clamp(y1, 0, h - 1);
                    const float al = sx - x0, be = sy - y0;
                    const float v4 = img.row(y0)[x0] * (1 - al) + img.row(y0)[x1] * al;
                    const float v5 = img.row(y1)[x0] * (1 - al) + img.row(y1)[x1] * al;
                    *o = v4 * (1 - be) + v5 * be;
                }
        }
        (void)opt;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom, std::vector<ncnn::VkMat>& top, ncnn::VkCompute& cmd,
                const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& image = bottom[0];
        const ncnn::VkMat& flow = bottom[1];
        ncnn::VkMat& out = top[0];
        out.create(image.w, image.h, image.c, image.elemsize, image.elempack, opt.blob_vkallocator);
        if (out.empty())
            return -100;
        std::vector<ncnn::VkMat> bindings = {image, flow, out};
        std::vector<ncnn::vk_constant_type> constants(4);
        constants[0].i = out.w;
        constants[1].i = out.h;
        constants[2].i = out.c;
        constants[3].i = (int)out.cstep;
        const ncnn::Pipeline* p = image.elempack == 4 ? pipeline4_ : pipeline_;
        cmd.record_pipeline(p, bindings, constants, out);
        return 0;
    }

private:
    ncnn::Pipeline* Make(const char* src, std::vector<uint32_t>& spirv, ncnn::Mutex& mu, const ncnn::Option& opt,
                         const std::vector<ncnn::vk_specialization_type>& spec)
    {
        {
            ncnn::MutexLockGuard guard(mu);
            if (spirv.empty())
                ncnn::compile_spirv_module(src, (int)std::strlen(src), opt, spirv);
        }
        auto* p = new ncnn::Pipeline(vkdev);
        p->set_optimal_local_size_xyz();
        p->create(spirv.data(), spirv.size() * 4, spec);
        return p;
    }

    ncnn::Pipeline* pipeline_ = nullptr;
    ncnn::Pipeline* pipeline4_ = nullptr;
    static std::vector<uint32_t> spirv1_, spirv4_;
    static ncnn::Mutex mu1_, mu4_;
};
std::vector<uint32_t> Warp::spirv1_, Warp::spirv4_;
ncnn::Mutex Warp::mu1_, Warp::mu4_;

ncnn::Layer* WarpCreator(void*) { return new Warp; }

bool Fail(std::string* err, const std::string& msg)
{
    if (err)
        *err = msg;
    return false;
}

// One frame as RIFE input: planar RGB, 0..1 (clamped), zero-padded to (wp, hp).
ncnn::Mat ToInput(const cv::Mat& small, const ChannelOrder& o, int wp, int hp)
{
    ncnn::Mat m(wp, hp, 3);
    m.fill(0.0f);
    const bool isFloat = small.depth() == CV_32F;
    const int ch[3] = {o.r, o.g, o.b};
    cv::parallel_for_(cv::Range(0, small.rows), [&](const cv::Range& rows) {
        for (int q = 0; q < 3; ++q)
        {
            float* dst = m.channel(q);
            for (int y = rows.start; y < rows.end; ++y)
            {
                float* d = dst + (size_t)y * wp;
                if (isFloat)
                {
                    const float* s = small.ptr<float>(y) + ch[q];
                    for (int x = 0; x < small.cols; ++x, s += 4)
                        d[x] = std::clamp(*s, 0.0f, 1.0f);
                }
                else
                {
                    const uchar* s = small.ptr<uchar>(y) + ch[q];
                    for (int x = 0; x < small.cols; ++x, s += 4)
                        d[x] = *s * (1.0f / 255.0f);
                }
            }
        }
    });
    return m;
}

// Downloaded blob -> fp32, one element per channel.
ncnn::Mat Unpack(const ncnn::Mat& m, const ncnn::Option& opt)
{
    ncnn::Mat a = m;
    if (a.elempack != 1)
    {
        ncnn::Mat b;
        ncnn::convert_packing(a, b, 1, opt);
        a = b;
    }
    if (a.elembits() == 16)
    {
        ncnn::Mat b;
        ncnn::cast_float16_to_float32(a, b, opt);
        a = b;
    }
    return a;
}

class EngineImpl final : public Engine
{
public:
    bool Init(const std::wstring& modelDir, std::string* err)
    {
#ifdef __APPLE__
        const std::string driver = VulkanDriverPath();
        if (ncnn::create_gpu_instance(driver.empty() ? nullptr : driver.c_str()) != 0 || ncnn::get_gpu_count() <= 0)
            return Fail(err, driver.empty() ? "no Vulkan GPU (libMoltenVK.dylib not found)" : "no Vulkan GPU (MoltenVK)");
        // Apple's paravirtual GPU (macOS virtual machines, e.g. GitHub's Mac
        // runners) crashes in its driver when MoltenVK fills a texture, which
        // ncnn's device setup does: no Quality High there (renders as Normal)
        if (const char* name = ncnn::get_gpu_info(ncnn::get_default_gpu_index()).device_name();
            name && std::strstr(name, "Paravirtual"))
            return Fail(err, std::string("virtual GPU not supported (") + name + ")");
#else
        if (ncnn::create_gpu_instance() != 0 || ncnn::get_gpu_count() <= 0)
            return Fail(err, "no Vulkan GPU");
#endif
        vkdev_ = ncnn::get_gpu_device(ncnn::get_default_gpu_index());
        if (!vkdev_)
            return Fail(err, "no Vulkan device");
        ncnn::Option opt;
        opt.use_vulkan_compute = true;
        opt.use_fp16_packed = true;
        opt.use_fp16_storage = true;
        // (16-bit arithmetic: no faster on an RTX 5070 Ti, Dec 2026 - 134 ms either
        // way for 6 passes at 1080p - and the output differs slightly: left off)
        opt.use_fp16_arithmetic = false;
        opt.use_int8_storage = false;
        opt.num_threads = 1;
        net_.opt = opt;
        net_.set_vulkan_device(vkdev_);
        net_.register_custom_layer("rife.Warp", WarpCreator);
        for (const char* name : {"flownet.param", "flownet.bin"})
        {
            FILE* fp = OpenRead(std::filesystem::path(modelDir) / name);
            if (!fp)
                return Fail(err, "RIFE model missing (rife-v4.6/flownet.param / .bin next to the plugin)");
            const int r = std::strstr(name, ".param") ? net_.load_param(fp) : net_.load_model(fp);
            std::fclose(fp);
            if (r != 0)
                return Fail(err, "RIFE model failed to load");
        }
        name_ = vkdev_->info.device_name();
        return true;
    }

    bool Estimate(const cv::Mat* const* frames, int nFrames, const ChannelOrder& order, int maxPixels, Segment* segs,
                  int nSegs, std::string* err) override
    {
        std::vector<char> used(std::max(nFrames, 0), 0);
        const cv::Mat* first = nullptr;
        for (int i = 0; i < nSegs; ++i)
            for (const int k : {segs[i].a, segs[i].b})
            {
                if (k < 0 || k >= nFrames || !frames[k] || frames[k]->empty())
                    return Fail(err, "RIFE: a segment's frame is missing");
                if (!first)
                    first = frames[k];
                if (frames[k]->size() != first->size() || frames[k]->type() != first->type())
                    return Fail(err, "RIFE: frames differ in size or type");
                used[k] = 1;
            }
        if (!first)
            return true; // nothing asked
        const int W = first->cols, H = first->rows;
        int aw = W, ah = H;
        AnalysisSize(W, H, maxPixels, &aw, &ah);
        const int wp = (aw + 31) / 32 * 32, hp = (ah + 31) / 32 * 32;
        // each frame once, whichever segments use it
        std::vector<ncnn::Mat> in(nFrames);
        for (int k = 0; k < nFrames; ++k)
        {
            if (!used[k])
                continue;
            cv::Mat small = *frames[k];
            if (aw != W || ah != H)
                cv::resize(*frames[k], small, cv::Size(aw, ah), 0, 0, cv::INTER_AREA);
            in[k] = ToInput(small, order, wp, hp);
        }
        // only the GPU part is serialised: the CPU preparation above overlaps
        // with another render's inference (Premiere renders frames in parallel)
        std::lock_guard<std::mutex> lock(mu_);

        ncnn::VkAllocator* blob = vkdev_->acquire_blob_allocator();
        ncnn::VkAllocator* staging = vkdev_->acquire_staging_allocator();
        ncnn::Option opt = net_.opt;
        opt.blob_vkallocator = blob;
        opt.workspace_vkallocator = blob;
        opt.staging_vkallocator = staging;
        bool ok = true;
        {
            ncnn::VkCompute cmd(vkdev_);
            std::vector<ncnn::VkMat> ing(nFrames);
            for (int k = 0; k < nFrames; ++k)
                if (used[k])
                    cmd.record_upload(in[k], ing[k], opt); // casts to fp16 storage and packs as the network expects
            for (int sg = 0; sg < nSegs && ok; ++sg)
            {
                const std::vector<float>& ts = segs[sg].ts;
                std::vector<Field>* out = &segs[sg].fields;
                const ncnn::VkMat& in0g = ing[segs[sg].a];
                const ncnn::VkMat& in1g = ing[segs[sg].b];
                out->assign(ts.size(), Field());
                for (size_t i = 0; i < ts.size() && ok; ++i)
                {
                    ncnn::VkMat fg, mg;
                    const ncnn::VkMat tg = Timestep(ts[i], wp, hp, cmd, opt);
                    ncnn::Extractor ex = net_.create_extractor();
                    ex.set_blob_vkallocator(blob);
                    ex.set_workspace_vkallocator(blob);
                    ex.set_staging_vkallocator(staging);
                    ex.input("in0", in0g);
                    ex.input("in1", in1g);
                    ex.input("in2", tg);
                    // final flows (4 channels) and the blend mask after the sigmoid: see
                    // the end of flownet.param (out0 = warp(in0, flow[0:2]) * mask +
                    // warp(in1, flow[2:4]) * (1 - mask))
                    if (ex.extract("327", fg, cmd) != 0 || ex.extract("332", mg, cmd) != 0)
                    {
                        ok = Fail(err, "RIFE: inference failed");
                        break;
                    }
                    ncnn::Mat fc, mc;
                    cmd.record_download(fg, fc, opt); // back to fp32
                    cmd.record_download(mg, mc, opt);
                    if (cmd.submit_and_wait() != 0)
                    {
                        ok = Fail(err, "RIFE: GPU submit failed");
                        break;
                    }
                    cmd.reset();
                    Field& fld = (*out)[i];
                    if (fc.c == 1 && fc.elempack == 4 && fc.elembits() == 32 && mc.c == 1 && mc.elempack == 1 &&
                        mc.elembits() == 32 && fc.w >= aw && fc.h >= ah && mc.w >= aw && mc.h >= ah)
                    {
                        // the 4 flow channels arrive packed per pixel: exactly the float4 field the
                        // CUDA side wants, so hand the downloaded buffers over without converting
                        fld.flow = cv::Mat(ah, aw, CV_32FC4, fc.data, (size_t)fc.w * fc.elemsize);
                        fld.mask = cv::Mat(ah, aw, CV_32FC1, mc.data, (size_t)mc.w * mc.elemsize);
                        fld.keep = std::make_shared<std::pair<ncnn::Mat, ncnn::Mat>>(fc, mc);
                        continue;
                    }
                    const ncnn::Mat f = Unpack(fc, opt), m = Unpack(mc, opt); // other layouts: convert
                    if (f.c < 4 || m.c < 1 || f.w < aw || f.h < ah)
                    {
                        ok = Fail(err, "RIFE: unexpected output shape");
                        break;
                    }
                    fld.flow.create(ah, aw, CV_32FC4);
                    fld.mask.create(ah, aw, CV_32FC1);
                    for (int y = 0; y < ah; ++y)
                    {
                        float* d = fld.flow.ptr<float>(y);
                        const float* c0 = f.channel(0).row(y);
                        const float* c1 = f.channel(1).row(y);
                        const float* c2 = f.channel(2).row(y);
                        const float* c3 = f.channel(3).row(y);
                        for (int x = 0; x < aw; ++x, d += 4)
                        {
                            d[0] = c0[x];
                            d[1] = c1[x];
                            d[2] = c2[x];
                            d[3] = c3[x];
                        }
                        std::memcpy(fld.mask.ptr<float>(y), m.channel(0).row(y), sizeof(float) * aw);
                    }
                }
            }
        }
        vkdev_->reclaim_blob_allocator(blob);
        vkdev_->reclaim_staging_allocator(staging);
        return ok;
    }

private:
    // RIFE's time input is a constant map the size of the frame. On 2:1
    // cadences (50p -> 25p) the sample times are the same for every frame, so
    // the uploaded maps are kept on the GPU and reused. On 59.94p -> 25p they
    // don't repeat (the phase cycles through 1250 values) and every sample
    // builds and uploads its map: ~1 ms each, ~6 ms per frame (Dec 2026,
    // RTX 5070 Ti). Rounding the times to 1/64 frame makes them repeat and
    // saves that, but moves each sample by up to 1/128 frame: not done.
    ncnn::VkMat Timestep(float t, int wp, int hp, ncnn::VkCompute& cmd, const ncnn::Option& opt)
    {
        t = std::clamp(t, 0.0f, 1.0f);
        const long long key = ((long long)wp << 40) ^ ((long long)hp << 20) ^ (long long)std::lround(t * 100000.0f);
        for (auto& e : timesteps_)
            if (e.first == key)
                return e.second;
        if (!timestepAlloc_)
            timestepAlloc_ = std::make_unique<ncnn::VkBlobAllocator>(vkdev_);
        ncnn::Mat tm(wp, hp, 1);
        tm.fill(t);
        ncnn::Option o = opt;
        o.blob_vkallocator = timestepAlloc_.get();
        ncnn::VkMat g;
        cmd.record_upload(tm, g, o);
        if (timesteps_.size() >= kMaxTimesteps)
            timesteps_.erase(timesteps_.begin()); // oldest first
        timesteps_.emplace_back(key, g);
        return g;
    }

    static constexpr size_t kMaxTimesteps = 48; // ~4 MB each at 2 MP (fp16)
    std::unique_ptr<ncnn::VkBlobAllocator> timestepAlloc_;    // declared first: outlives the maps below
    std::vector<std::pair<long long, ncnn::VkMat>> timesteps_;
    std::mutex mu_;
    const ncnn::VulkanDevice* vkdev_ = nullptr;
    ncnn::Net net_;
    std::string name_;
};

} // namespace

void AnalysisSize(int W, int H, int maxPixels, int* aw, int* ah)
{
    const double s = std::min(1.0, std::sqrt((double)maxPixels / ((double)W * H)));
    *aw = std::max(32, (int)std::lround(W * s));
    *ah = std::max(32, (int)std::lround(H * s));
    if (s >= 1.0)
        return;
    // A whole-number reduction when one lands near the budget: UHD at the
    // 1080p setting (2.1 MP) is then exactly 1920 x 1080, not 1932 x 1087.
    // Halving (or 1/3, 1/4) is what cv::resize does several times faster
    // than an odd ratio; on 32-bit float UHD frames the odd ratio took about
    // as long as RIFE itself (Nov 2026 log: ~170 of 336 ms).
    const int d = (int)std::lround(1.0 / s);
    if (d < 2 || W % d != 0 || H % d != 0 || W / d < 32 || H / d < 32)
        return;
    const double pixels = (double)(W / d) * (H / d);
    if (pixels <= 1.06 * maxPixels && pixels >= 0.85 * maxPixels)
    {
        *aw = W / d;
        *ah = H / d;
    }
}

std::unique_ptr<Engine> Engine::Create(const std::wstring& modelDir, std::string* err)
{
    auto e = std::make_unique<EngineImpl>();
    if (!e->Init(modelDir, err))
        return nullptr;
    return e;
}

std::wstring DefaultModelDir()
{
#ifdef _WIN32
    HMODULE h = nullptr;
    wchar_t path[MAX_PATH] = {0};
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&DefaultModelDir), &h) &&
        GetModuleFileNameW(h, path, MAX_PATH))
    {
        std::wstring dir(path);
        const size_t slash = dir.find_last_of(L"\\/");
        if (slash != std::wstring::npos)
            dir.resize(slash);
        return dir + L"\\rife-v4.6";
    }
    return L"rife-v4.6";
#else
    // plugin bundle: Contents/Resources/rife-v4.6; offline tools: next to the binary
    const std::filesystem::path dir = ModuleDir();
    std::error_code ec;
    const std::filesystem::path inBundle = dir / ".." / "Resources" / "rife-v4.6";
    return (std::filesystem::exists(inBundle, ec) ? inBundle : dir / "rife-v4.6").wstring();
#endif
}

} // namespace oe::rife
