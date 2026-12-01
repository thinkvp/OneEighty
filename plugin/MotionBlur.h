#pragma once
// Optical-flow motion blur (host independent; port of prototype/oneeighty.py "flow" mode).

#include <opencv2/core.hpp>

namespace oe
{

struct ChannelOrder
{
    int r, g, b, a; // byte index of each channel within a 4-byte pixel
};
constexpr ChannelOrder kBGRA{2, 1, 0, 3};
constexpr ChannelOrder kARGB{1, 2, 3, 0};

struct BlurSettings
{
    double halfWidth = 0.25; // synthetic blur half-width, in source-frame intervals
    int flowWidth = 960;     // width at which motion is estimated
    int maxSamples = 64;     // cap on samples per pixel
    // Long smears are sampled from a downscaled copy (mip level) so cost stays
    // bounded: a pixel switches to the next level once its smear exceeds
    // mipThreshold samples. 0 disables (always full resolution).
    int mipThreshold = 32; // UHD test: 2x faster than exact, 49.6 dB vs exact (24 was 3.6x but 40.9 dB)
    int maxMipLevel = 3;
    // Time of the wanted output frame relative to `cur`, in source-frame
    // intervals (-0.5..0.5). Non-zero when source and timeline rates don't
    // divide evenly (59.94p on 25p): the blur window is shifted to that time.
    double centerOffset = 0.0;
    bool showVectors = false; // draw the motion field instead of blurring
    int disPreset = 2;        // cv::DISOpticalFlow preset (0 ultrafast, 1 fast, 2 medium)
    bool refineEdges = true;  // clean up motion spilling past moving objects' outlines
    // Quality Normal (as the GPU path, see gpu/GpuMotionBlur.h): with both
    // prev and next, cur's motion from both sides, each weighted by its
    // forward/backward check (twoSided); and the layered blur, where a
    // clearly faster layer passing over a pixel covers it for its share of
    // the shutter (layered).
    bool twoSided = false;
    bool layered = false;
};

struct BlurStats
{
    double flowMs = 0, blurMs = 0, avgSamples = 0, maxSpeedPx = 0;
};

// Half-width of the blur to add (source-frame units). The source frame already
// holds srcShutter/360 of a source interval; we want targetShutter/360 of an
// output interval. Widths combine like standard deviations ("variance" rule,
// which matched a real shutter best in prototype/validate.py).
double BlurHalfWidth(double srcFps, double outFps, double srcShutterDeg, double targetShutterDeg);

// Dense motion from `from` to `to` (OpenCV DIS) estimated at
// `flowWidth` and returned at that reduced size (CV_32FC2), in full-res pixels:
// from(x) ~ to(x + f(x)). Used to feed the GPU blur in the hybrid path.
// disPreset: cv::DISOpticalFlow::PRESET_ULTRAFAST / PRESET_FAST / PRESET_MEDIUM
// refineEdges: clean up motion spilling past moving objects' outlines (see
// RefineFlowEdges in MotionBlur.cpp).
cv::Mat EstimateFlow(const cv::Mat& from, const cv::Mat& to, const ChannelOrder& order, int flowWidth,
                     int disPreset = 2 /* PRESET_MEDIUM */, bool refineEdges = true);

// Both directions between a and b (a->b and b->a, same convention as
// EstimateFlow), each frame downscaled once.
void EstimateFlowPair(const cv::Mat& a, const cv::Mat& b, const ChannelOrder& order, int flowWidth, cv::Mat& fab,
                      cv::Mat& fba, int disPreset = 2 /* PRESET_MEDIUM */, bool refineEdges = true);

// Mean |a-b| per channel (0..255; float frames: 0..1 = 0..255) on a 64x64
// sample grid of two 4-channel frames; -1 if not comparable.
double SampledDiff(const cv::Mat& a, const cv::Mat& b);

// Shot changes around a frame pair. Footage that was edited before it reached
// the timeline (or a nested sequence) can cut inside the clip. Exact frame
// timing builds each output frame from source frames A and B either side of
// its moment, with the frame before A (P) and after B (N) for the motion:
// across a cut that blends two shots and smears them along motion that
// doesn't exist. A cut shows as a difference between two frames that stands
// far above the differences next to it (a fast pan or a flash raises its
// neighbours too; a dissolve raises none far enough).
struct Cuts
{
    bool ab = false; // A and B are different shots: use the nearer one alone
    bool pa = false; // P belongs to the shot before A's: leave it out of the motion
    bool bn = false; // N belongs to the shot after B's
    double dab = -1, dpa = -1, dbn = -1; // the differences (SampledDiff), -1 = frame missing
};
// P / N may be null (not fetched, clip edges). Without either, nothing is
// called a cut: there is nothing to compare A-B against.
Cuts FindCuts(const cv::Mat* P, const cv::Mat& A, const cv::Mat& B, const cv::Mat* N);

// Colour for a motion vector (hue = direction, saturation = speed / norm), RGB 0..1.
void VectorColour(float vx, float vy, float norm, float rgb[3]);

// prev/next may be empty (clip edges). All images CV_8UC4, same size; out must
// be allocated and must not alias the inputs.
void FlowMotionBlur(const cv::Mat& prev, const cv::Mat& cur, const cv::Mat& next, cv::Mat& out,
                    const ChannelOrder& order, const BlurSettings& s, BlurStats* stats = nullptr);

} // namespace oe
