#include "RifeShutter.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace oe::rife
{

bool RenderShutter(Engine& rife, gpu::Engine& gpu, const ShutterFrames& f, const ChannelOrder& order, bool argb8,
                   double t, double halfWidth, int nSamples, int maxPixels, bool showVectors, void* out,
                   size_t outRowBytes, ShutterStats* stats, std::string* err, int samplesPerPass)
{
    using Clock = std::chrono::steady_clock;
    if (!f.A || !f.B)
    {
        if (err)
            *err = "High (RIFE): frames A and B are required";
        return false;
    }
    const int n = halfWidth > 1e-4 ? std::max(1, nSamples) : 1;
    // segment s covers times [s, s+1): -1 = (P, A), 0 = (A, B), 1 = (B, N)
    const cv::Mat* src[4] = {f.P, f.A, f.B, f.N};
    std::vector<float> ts[3];
    for (int i = 0; i < n; ++i)
    {
        double ti = n == 1 ? t : t - halfWidth + (i + 0.5) / n * 2.0 * halfWidth;
        if (ti < 0.0 && !f.P)
            ti = 0.0; // window reaches before A but P isn't available: hold A
        if (ti > 1.0 && !f.N)
            ti = 1.0; // ... after B without N: hold B
        int seg = (int)std::floor(ti);
        seg = std::clamp(seg, -1, 1);
        if (seg == 1 && ti == 1.0)
            seg = 0; // exactly B: use (A, B) at 1 rather than needing N
        if (seg == -1 && !f.P)
            seg = 0;
        if (seg == 1 && !f.N)
            seg = 0;
        ts[seg + 1].push_back((float)(ti - seg));
    }

    // samplesPerPass > 1: groups of neighbouring samples share a pass at
    // their mean time. sampleT: every sample's own time; pass: which of the
    // segment's passes it uses; ts becomes the passes' times.
    if (!gpu.ScalesSampleFields())
        samplesPerPass = 1;
    std::vector<float> sampleT[3];
    std::vector<int> pass[3];
    for (int k = 0; k < 3; ++k)
    {
        sampleT[k] = ts[k];
        const int m = (int)ts[k].size();
        pass[k].resize(m);
        const int a = samplesPerPass > 1 ? (m + samplesPerPass - 1) / samplesPerPass : m;
        std::vector<float> mean(a, 0.0f);
        std::vector<int> count(a, 0);
        for (int j = 0; j < m; ++j)
        {
            const int g = a == m ? j : j * a / m;
            pass[k][j] = g;
            mean[g] += ts[k][j];
            ++count[g];
        }
        if (a != m)
        {
            for (int g = 0; g < a; ++g)
                mean[g] /= (float)count[g];
            ts[k] = mean;
        }
    }

    // frames used, compacted for the GPU call
    std::vector<gpu::HostImage> frames;
    int index[4] = {-1, -1, -1, -1};
    auto use = [&](int k) {
        if (index[k] < 0)
        {
            const cv::Mat& m = *src[k];
            index[k] = (int)frames.size();
            frames.push_back({m.data, m.step, m.cols, m.rows, argb8 && m.depth() != CV_32F, m.depth() == CV_32F});
        }
        return index[k];
    };

    // An engine working on the GPU engine's own device (TensorRT): one call
    // does it all there, the frames reduced, the network run per pass and
    // each sample warped from the field where it lies.
    if (gpu::FieldSource* dev = rife.DeviceFields())
    {
        int aw = f.A->cols, ah = f.A->rows;
        AnalysisSize(f.A->cols, f.A->rows, maxPixels, &aw, &ah);
        std::vector<gpu::TimeSample> samples;
        ShutterStats st;
        for (int k = 0; k < 3; ++k)
        {
            if (sampleT[k].empty())
                continue;
            ++st.pairs;
            st.passes += (int)ts[k].size();
            const int i0 = use(k), i1 = use(k + 1);
            for (size_t j = 0; j < sampleT[k].size(); ++j)
            {
                gpu::TimeSample s;
                s.frame0 = i0;
                s.frame1 = i1;
                s.weight = 1.0f / n;
                const float tj = sampleT[k][j], ta = ts[k][pass[k][j]];
                s.passTime = ta;
                if (tj != ta)
                {
                    s.scale0 = ta > 1e-4f ? tj / ta : 1.0f;
                    s.scale1 = 1.0f - ta > 1e-4f ? (1.0f - tj) / (1.0f - ta) : 1.0f;
                    s.maskOdds = s.scale0 > 1e-6f ? std::min(1e6f, s.scale1 / s.scale0) : 1e6f;
                }
                samples.push_back(s);
            }
        }
        gpu::Stats gs;
        const bool ok = gpu.ProcessShutter(frames.data(), (int)frames.size(), samples.data(), (int)samples.size(), aw,
                                           ah, *dev, out, outRowBytes, showVectors, &gs, err);
        st.samples = (int)samples.size();
        st.rifeMs = gs.flowMs;
        st.gpuMs = std::max(0.0, gs.gpuMs - gs.flowMs);
        if (stats)
            *stats = st;
        return ok;
    }

    // every segment in one call: each frame is prepared for RIFE once
    Segment segs[3];
    int segK[3] = {0, 0, 0}; // which of ts / sampleT / pass
    int nSegs = 0;
    for (int seg = -1; seg <= 1; ++seg)
    {
        if (ts[seg + 1].empty())
            continue;
        segs[nSegs].a = seg + 1; // indices into src
        segs[nSegs].b = seg + 2;
        segs[nSegs].ts = std::move(ts[seg + 1]);
        segK[nSegs] = seg + 1;
        ++nSegs;
    }
    std::vector<gpu::TimeSample> samples;
    ShutterStats st;
    const auto t0 = Clock::now();
    if (!rife.Estimate(src, 4, order, maxPixels, segs, nSegs, err))
        return false;
    st.pairs = nSegs;
    for (int i = 0; i < nSegs; ++i)
    {
        const int i0 = use(segs[i].a), i1 = use(segs[i].b);
        const int k = segK[i];
        st.passes += (int)segs[i].fields.size();
        for (size_t j = 0; j < sampleT[k].size(); ++j)
        {
            const Field& fl = segs[i].fields[pass[k][j]];
            gpu::TimeSample s;
            s.frame0 = i0;
            s.frame1 = i1;
            s.weight = 1.0f / n;
            s.field = {fl.flow.data, fl.flow.step, fl.mask.data, fl.mask.step, fl.flow.cols, fl.flow.rows};
            const float tj = sampleT[k][j], ta = segs[i].ts[pass[k][j]];
            if (tj != ta) // the pass was run for another time: motion scaled to this one
            {
                s.scale0 = ta > 1e-4f ? tj / ta : 1.0f;
                s.scale1 = 1.0f - ta > 1e-4f ? (1.0f - tj) / (1.0f - ta) : 1.0f;
                s.maskOdds = s.scale0 > 1e-6f ? std::min(1e6f, s.scale1 / s.scale0) : 1e6f;
            }
            samples.push_back(s);
        }
    }
    st.rifeMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    gpu::Stats gs;
    const bool ok = gpu.ProcessSamples(frames.data(), (int)frames.size(), samples.data(), (int)samples.size(), out,
                                       outRowBytes, showVectors, &gs, err);
    st.samples = (int)samples.size();
    st.gpuMs = gs.gpuMs;
    if (stats)
        *stats = st;
    return ok;
}

} // namespace oe::rife
