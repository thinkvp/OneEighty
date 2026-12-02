// See PremiereGpu.h. Premiere SDK headers only (sdk/premiere/Examples/Headers).

#include "PremiereGpu.h"

#ifdef NOMINMAX
    #undef NOMINMAX // the build defines it; PrSDKTypes.h defines it again
#endif
#include "PrSDKGPUDeviceSuite.h"
#include "PrSDKGPUFilter.h"

#include "OneEightyParams.h" // oe::Log

// ---------------------------------------------------------------------------
// Premiere GPU filter entry that declines every instance.
//
// OneEighty renders through its After Effects API entry (EffectMain) and runs
// its engine in Premiere's CUDA context from there; it has no use for a
// Premiere GPU filter. The entry is here for the sake of the OTHER effects in
// the project.
//
// Measured 2 Dec 2026, Premiere Pro 26.3.2 (CUDA): when an effect module that
// has no GPU filter entry is loaded after start-up (the normal case: Premiere
// loads a known plug-in when a project that uses it opens, or when it is first
// applied), Premiere renders every third-party GPU filter in software for the
// rest of the session - ProMatch and ProNoise fell back to their software
// Render with OneEighty merely present, never rendered. A stub with nothing
// but the PiPL and an empty GlobalSetup did the same, whatever its out flags,
// so it is not the engine, TensorRT, a second CUDA context or a thread. Only
// when Premiere rescans the module at start-up (the first launch after the
// file changed) was the session clean, which is what hid this in earlier
// tests: every one of them followed a rebuild.
//
// With this entry exported the drop does not happen. CreateInstance fails, on
// which Premiere renders the effect through EffectMain, exactly as before.
// ---------------------------------------------------------------------------
namespace
{
prSuiteError GpuCreateInstance(PrGPUFilterInstance* ioInstanceData)
{
    ioInstanceData->ioPrivatePluginData = nullptr;
    return suiteError_Fail; // declined: Premiere uses the software entry
}

prSuiteError GpuDisposeInstance(PrGPUFilterInstance* ioInstanceData)
{
    ioInstanceData->ioPrivatePluginData = nullptr;
    return suiteError_NoError;
}

prSuiteError GpuGetFrameDependencies(PrGPUFilterInstance*, const PrGPUFilterRenderParams*, csSDK_int32*,
                                     PrGPUFilterFrameDependency*)
{
    return suiteError_NotImplemented;
}

prSuiteError GpuPrecompute(PrGPUFilterInstance*, const PrGPUFilterRenderParams*, csSDK_int32, PPixHand)
{
    return suiteError_NoError;
}

prSuiteError GpuRender(PrGPUFilterInstance*, const PrGPUFilterRenderParams*, const PPixHand*, csSDK_size_t, PPixHand*)
{
    return suiteError_Fail; // not reached: no instance is ever created
}
} // namespace

extern "C" __declspec(dllexport) prSuiteError xGPUFilterEntry(csSDK_uint32 inHostInterfaceVersion,
                                                              csSDK_int32* /*ioIndex*/, prBool inStartup,
                                                              piSuitesPtr /*piSuites*/, PrGPUFilter* outFilter,
                                                              PrGPUFilterInfo* outFilterInfo)
{
    if (inStartup)
    {
        outFilter->CreateInstance = GpuCreateInstance;
        outFilter->DisposeInstance = GpuDisposeInstance;
        outFilter->GetFrameDependencies = GpuGetFrameDependencies;
        outFilter->Precompute = GpuPrecompute;
        outFilter->Render = GpuRender;
        outFilterInfo->outMatchName = PrSDKString(); // empty: the effect of this module's PiPL
        outFilterInfo->outInterfaceVersion = PrSDKGPUFilterInterfaceVersion;
        oe::Log("GPU filter entry registered (host interface %u); instances are declined", (unsigned)inHostInterfaceVersion);
    }
    return suiteError_NoError;
}

namespace oe::premiere
{
namespace
{
constexpr csSDK_uint32 kDevice = 0;

class Device final : public gpu::HostDevice
{
public:
    Device(const PrSDKGPUDeviceSuite* s, void* ctx) : s_(s), ctx_(ctx) {}
    void* Context() override { return ctx_; }
    bool Acquire() override { return s_->AcquireExclusiveDeviceAccess(kDevice) == suiteError_NoError; }
    void Release() override { s_->ReleaseExclusiveDeviceAccess(kDevice); }
    void* Allocate(size_t bytes) override
    {
        void* p = nullptr;
        return s_->AllocateDeviceMemory(kDevice, bytes, &p) == suiteError_NoError ? p : nullptr;
    }
    void Free(void* p) override { s_->FreeDeviceMemory(kDevice, p); }

private:
    const PrSDKGPUDeviceSuite* s_;
    void* ctx_;
};
} // namespace

const char* GpuDeviceSuiteName() { return kPrSDKGPUDeviceSuite; }
int GpuDeviceSuiteVersion() { return kPrSDKGPUDeviceSuiteVersion; }

GpuDeviceInfo DeviceInfo(const void* suite)
{
    GpuDeviceInfo r;
    PrGPUDeviceInfo info = {};
    r.err = (int)static_cast<const PrSDKGPUDeviceSuite*>(suite)->GetDeviceInfo(kPrSDKGPUDeviceSuiteVersion, kDevice,
                                                                                &info);
    if (r.err != suiteError_NoError)
        return r;
    r.framework = (int)info.outDeviceFramework;
    r.cuda = info.outDeviceFramework == PrGPUDeviceFramework_CUDA;
    r.meetsMinimum = info.outMeetsMinimumRequirementsForAcceleration != 0;
    r.context = info.outContextHandle;
    return r;
}

std::unique_ptr<gpu::HostDevice> MakeHostDevice(const void* suite, void* context)
{
    return std::make_unique<Device>(static_cast<const PrSDKGPUDeviceSuite*>(suite), context);
}

} // namespace oe::premiere
