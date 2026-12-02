#pragma once
// RIFE (Real-time Intermediate Flow Estimation, v4.6 network, MIT) run with
// ncnn on the GPU through Vulkan, used by Quality "High".
//
// RIFE builds a frame at any time t between two frames as
//     mask * warp(frame0, flow0) + (1 - mask) * warp(frame1, flow1)
// OneEighty takes only the motion (flow0 / flow1) and the blend mask from the
// network and does the warping and blending itself on the original frames
// (gpu/GpuMotionBlur), so 10-bit / log / 32-bit float footage keeps its
// precision and values above 1.0 survive. RIFE itself sees an RGB copy
// clamped to 0..1 at a reduced "analysis" size.

#include "../MotionBlur.h" // ChannelOrder

#include <memory>
#include <string>
#include <vector>

namespace oe::gpu
{
class FieldSource; // gpu/GpuMotionBlur.h
}

namespace oe::rife
{

struct Field
{
    cv::Mat flow; // CV_32FC4 at the analysis size: (f0x, f0y, f1x, f1y) in analysis pixels; sample frame0 at x + f0
    cv::Mat mask; // CV_32FC1 at the analysis size: weight of frame0 (frame1 gets 1 - mask)
    std::shared_ptr<void> keep; // owns the buffers flow / mask may point into
};

// The fields wanted between one pair of frames.
struct Segment
{
    int a = 0, b = 1;          // indices into the frames given to Estimate
    std::vector<float> ts;     // times between them, 0..1 (0 = a)
    std::vector<Field> fields; // out: one per time
};

class Engine
{
public:
    // modelDir: folder holding flownet.param / flownet.bin. Returns nullptr and
    // sets *err when Vulkan, a GPU or the model is missing.
    static std::unique_ptr<Engine> Create(const std::wstring& modelDir, std::string* err);
    virtual ~Engine() = default;

    // Interpolation fields for each segment: between frames[a] and frames[b]
    // (BGRA, 8-bit or float, all the same size; entries no segment uses may be
    // null) at each of its times. One call for all segments of an output
    // frame, so a frame two segments share (A sits in (P, A) and (A, B)) is
    // scaled down and handed to the GPU once. maxPixels: the analysis size is
    // the frame scaled down (never up) to about this many pixels (see
    // AnalysisSize). Thread-safe (the GPU part is serialised).
    virtual bool Estimate(const cv::Mat* const* frames, int nFrames, const ChannelOrder& order, int maxPixels,
                          Segment* segs, int nSegs, std::string* err) = 0;

    // An engine that makes its fields on the GPU engine's own device instead
    // (RIFE through TensorRT, RifeTrt.h) returns its field source here;
    // RenderShutter then goes through gpu::Engine::ProcessShutter and never
    // calls Estimate.
    virtual gpu::FieldSource* DeviceFields() { return nullptr; }

    // For the log (empty when there is nothing to say).
    virtual std::string Describe() const { return {}; }
};

// The size RIFE works at for a frame of W x H and a budget of maxPixels.
void AnalysisSize(int W, int H, int maxPixels, int* aw, int* ah);

// Folder of the model next to the plugin binary (<plugin dir>\rife-v4.6).
std::wstring DefaultModelDir();

} // namespace oe::rife
