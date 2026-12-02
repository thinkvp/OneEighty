// EXPERIMENT: RIFE through NVIDIA TensorRT for RTX (see RifeTrt.h).
//
// It works as a gpu::FieldSource: the GPU engine (gpu/GpuMotionBlur.cu,
// ProcessShutter) calls Field() with its own CUDA context current, hands over
// the two frames at the analysis size already on the device, and warps
// straight from the motion and mask left on the device. So nothing here ever
// makes a CUDA context of its own (in Premiere a second context sends
// third-party GPU effects to the CPU for the session), and every byte of
// device memory, TensorRT's own included, comes from the engine
// (gpu::DeviceMemory: Premiere's allocator there).

#include "RifeTrt.h"

#include "../gpu/GpuMotionBlur.h"

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda.h>
#include <cuda_runtime.h>

#ifdef _WIN32
    #include <windows.h>
#endif

#include <algorithm>
#include <fstream>
#include <iterator>
#include <mutex>
#include <set>
#include <vector>

namespace oe::rife
{
namespace
{

class Logger final : public nvinfer1::ILogger
{
public:
    void log(Severity severity, const char* msg) noexcept override
    {
        if (severity <= Severity::kERROR)
        {
            std::lock_guard<std::mutex> lock(mu_);
            last_ = msg ? msg : "";
        }
    }
    std::string Last()
    {
        std::lock_guard<std::mutex> lock(mu_);
        return last_;
    }

private:
    std::mutex mu_;
    std::string last_;
};

bool Fail(std::string* err, const std::string& msg)
{
    if (err)
        *err = msg;
    return false;
}

// TensorRT's device memory, taken from the engine that is calling us.
class EngineAllocator final : public nvinfer1::IGpuAsyncAllocator
{
public:
    void* allocateAsync(uint64_t size, uint64_t /*alignment*/, nvinfer1::AllocatorFlags /*flags*/,
                        cudaStream_t /*stream*/) noexcept override
    {
        if (size == 0)
            return nullptr;
        std::lock_guard<std::mutex> lock(mu_);
        if (!mem_)
            return nullptr; // only ever called from inside Field()
        void* p = mem_->Alloc((size_t)size);
        if (p)
            live_.insert(p);
        return p;
    }

    bool deallocateAsync(void* memory, cudaStream_t stream) noexcept override
    {
        if (!memory)
            return true;
        std::lock_guard<std::mutex> lock(mu_);
        if (!live_.erase(memory))
            return false;
        if (mem_)
        {
            if (stream)
                cudaStreamSynchronize(stream); // (stream-ordered: work queued on it may still use the block)
            mem_->Free(memory);
        }
        else
            later_.push_back(memory); // no engine bound: freed at the next Field()
        return true;
    }

    // The engine's memory for the length of a Field() call.
    void Bind(gpu::DeviceMemory* mem)
    {
        std::lock_guard<std::mutex> lock(mu_);
        mem_ = mem;
        if (mem_)
        {
            for (void* p : later_)
                mem_->Free(p);
            later_.clear();
        }
    }

private:
    std::mutex mu_;
    gpu::DeviceMemory* mem_ = nullptr;
    std::set<void*> live_;
    std::vector<void*> later_;
};

class TrtEngine final : public Engine, public gpu::FieldSource
{
public:
    TrtEngine(std::vector<char> model, bool prebuilt) : model_(std::move(model)), prebuilt_(prebuilt) {}

    ~TrtEngine() override
    {
        // TensorRT's objects own device memory of the GPU engine's context,
        // which is not current here: like that engine in Premiere, they live
        // until the process ends.
        (void)context_.release();
        (void)engine_.release();
        (void)runtime_.release();
    }

    gpu::FieldSource* DeviceFields() override { return this; }

    std::string Describe() const override { return note_; }

    bool Estimate(const cv::Mat* const*, int, const ChannelOrder&, int, Segment*, int, std::string* err) override
    {
        return Fail(err, "RIFE through TensorRT works on the GPU engine only");
    }

    bool Field(const float* frame0, const float* frame1, int aw, int ah, float t, gpu::DeviceMemory& mem,
               gpu::DeviceField* out, std::string* err) override
    {
        struct Bound
        {
            EngineAllocator& a;
            Bound(EngineAllocator& alloc, gpu::DeviceMemory* m) : a(alloc) { a.Bind(m); }
            ~Bound() { a.Bind(nullptr); }
        } bound(alloc_, &mem);

        if (!context_ && initError_.empty() && !Init())
            initError_ = "TensorRT: " + (log_.Last().empty() ? std::string("could not start") : log_.Last());
        if (!context_)
            return Fail(err, initError_);

        const size_t frameBytes = (size_t)3 * aw * ah * sizeof(float);
        if (aw != aw_ || ah != ah_)
        {
            if (!context_->setInputShape("frames", nvinfer1::Dims4{1, 6, ah, aw}) ||
                !context_->setInputShape("t", nvinfer1::Dims4{1, 1, 1, 1}))
                return Fail(err, "TensorRT: analysis size not supported (" + log_.Last() + ")");
            // the model pads to a multiple of 32 and returns the fields at that size
            const nvinfer1::Dims fd = context_->getTensorShape("flow");
            if (fd.nbDims != 4 || fd.d[3] != 4 || fd.d[1] < ah || fd.d[2] < aw)
                return Fail(err, "TensorRT: unexpected output shape");
            hp_ = (int)fd.d[1];
            wp_ = (int)fd.d[2];
            for (void** p : {&devIn_, &devFlow_, &devMask_})
            {
                if (*p)
                    mem.Free(*p);
                *p = nullptr;
            }
            aw_ = ah_ = 0;
            devIn_ = mem.Alloc(2 * frameBytes);
            devFlow_ = mem.Alloc((size_t)hp_ * wp_ * 4 * sizeof(float));
            devMask_ = mem.Alloc((size_t)hp_ * wp_ * sizeof(float));
            if (!devT_)
                devT_ = mem.Alloc(64);
            if (!devIn_ || !devFlow_ || !devMask_ || !devT_)
                return Fail(err, "TensorRT: out of GPU memory");
            context_->setTensorAddress("frames", devIn_);
            context_->setTensorAddress("t", devT_);
            context_->setTensorAddress("flow", devFlow_);
            context_->setTensorAddress("mask", devMask_);
            aw_ = aw;
            ah_ = ah;
        }
        const float tc = std::clamp(t, 0.0f, 1.0f);
        cudaMemcpyAsync(devIn_, frame0, frameBytes, cudaMemcpyDeviceToDevice, stream_);
        cudaMemcpyAsync((char*)devIn_ + frameBytes, frame1, frameBytes, cudaMemcpyDeviceToDevice, stream_);
        // (a pageable 4-byte copy is staged by the driver before the call returns)
        cudaMemcpyAsync(devT_, &tc, sizeof(float), cudaMemcpyHostToDevice, stream_);
        if (!context_->enqueueV3(stream_))
        {
            cudaStreamSynchronize(stream_);
            return Fail(err, "TensorRT: inference failed (" + log_.Last() + ")");
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess)
            return Fail(err, "TensorRT: CUDA error");
        out->flow = devFlow_;
        out->flowRowBytes = (size_t)wp_ * 4 * sizeof(float);
        out->mask = devMask_;
        out->maskRowBytes = (size_t)wp_ * sizeof(float);
        out->width = aw;
        out->height = ah;
        return true;
    }

private:
    // Loads the engine (a prebuilt one as it is; an ONNX model is built into
    // one first) and has TensorRT compile it for this GPU. Runs inside the
    // first Field() call: the GPU engine's context is current and the
    // allocator is bound.
    bool Init()
    {
        if (prebuilt_)
            return Load(model_.data(), model_.size());
        std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(log_));
        if (!builder)
            return false;
        builder->setGpuAllocator(&alloc_);
        std::unique_ptr<nvinfer1::INetworkDefinition> net(builder->createNetworkV2(0));
        std::unique_ptr<nvonnxparser::IParser> parser(net ? nvonnxparser::createParser(*net, log_) : nullptr);
        if (!parser || !parser->parse(model_.data(), model_.size()))
            return false;
        std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
        nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
        if (!config || !profile)
            return false;
        // one engine for every analysis size (540p .. 1440p settings, any aspect)
        profile->setDimensions("frames", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims4{1, 6, 32, 32});
        profile->setDimensions("frames", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims4{1, 6, 1080, 1920});
        profile->setDimensions("frames", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims4{1, 6, 2560, 2560});
        for (const auto sel : {nvinfer1::OptProfileSelector::kMIN, nvinfer1::OptProfileSelector::kOPT,
                               nvinfer1::OptProfileSelector::kMAX})
            profile->setDimensions("t", sel, nvinfer1::Dims4{1, 1, 1, 1});
        config->addOptimizationProfile(profile);
        std::unique_ptr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*net, *config));
        return plan && Load(plan->data(), plan->size());
    }

    bool Load(const void* plan, size_t size)
    {
        std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(log_));
        if (!runtime)
            return false;
        runtime->setGpuAllocator(&alloc_);
        std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(plan, size));
        std::unique_ptr<nvinfer1::IExecutionContext> context(engine ? engine->createExecutionContext() : nullptr);
        if (!context || cudaStreamCreate(&stream_) != cudaSuccess)
            return false;
        runtime_ = std::move(runtime);
        engine_ = std::move(engine);
        context_ = std::move(context);
        std::vector<char>().swap(model_); // (TensorRT holds the weights now)
        // A check for the log: nothing above may have woken the device's
        // primary CUDA context (a context besides the engine's own).
        CUdevice dev = 0;
        unsigned flags = 0;
        int active = -1;
        if (cuCtxGetDevice(&dev) == CUDA_SUCCESS)
            cuDevicePrimaryCtxGetState(dev, &flags, &active);
        note_ = std::string("TensorRT for RTX ready; device's primary CUDA context ") +
                (active == 1 ? "ACTIVE" : active == 0 ? "not active" : "unknown");
        return true;
    }

    std::vector<char> model_; // the engine or ONNX file, until TensorRT has loaded it
    const bool prebuilt_;     // model_ is an engine (made by tensorrt_rtx.exe: see build.bat), not ONNX
    Logger log_;
    EngineAllocator alloc_;
    std::string initError_;
    std::string note_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    cudaStream_t stream_ = nullptr;
    void* devIn_ = nullptr;   // both frames, planar: 6 x aw x ah
    void* devT_ = nullptr;    // the time
    void* devFlow_ = nullptr; // hp x wp x 4
    void* devMask_ = nullptr; // hp x wp
    int aw_ = 0, ah_ = 0, wp_ = 0, hp_ = 0;
};

} // namespace

std::unique_ptr<Engine> CreateTrt(const std::filesystem::path& onnx, std::string* err)
{
    // a prebuilt engine (.engine) needs TensorRT's runtime only; an ONNX model its parser too
    const bool prebuilt = onnx.extension() != ".onnx";
#ifdef _WIN32
    // TensorRT's DLLs are linked delay-loaded and sit next to the model: load
    // them by full path before anything of TensorRT is called, so the delayed
    // imports find the modules already in the process.
    const wchar_t* const dlls[] = {L"tensorrt_rtx_1_7.dll", L"tensorrt_onnxparser_rtx_1_7.dll"};
    for (int i = 0; i < (prebuilt ? 1 : 2); ++i)
        if (!LoadLibraryExW((onnx.parent_path() / dlls[i]).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH))
        {
            Fail(err, "TensorRT: " + std::filesystem::path(dlls[i]).string() + " not found next to the model");
            return nullptr;
        }
#endif
    std::ifstream f(onnx, std::ios::binary);
    std::vector<char> model((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (!f || model.empty())
    {
        Fail(err, "TensorRT: model not found (" + onnx.filename().string() + ")");
        return nullptr;
    }
    return std::make_unique<TrtEngine>(std::move(model), prebuilt);
}

std::unique_ptr<Engine> CreateTrtNextToPlugin(std::string* err)
{
#ifdef _WIN32
    const std::filesystem::path dir = std::filesystem::path(DefaultModelDir()).parent_path() / L"tensorrt-rtx";
    // the engine build.bat makes; an ONNX model in its place (with the parser DLL) works too
    std::error_code ec;
    const std::filesystem::path engine = dir / L"rife46_fields_fp16.engine";
    return CreateTrt(std::filesystem::exists(engine, ec) ? engine : dir / L"rife46_fields_fp16.onnx", err);
#else
    Fail(err, "TensorRT: Windows only");
    return nullptr;
#endif
}

} // namespace oe::rife
