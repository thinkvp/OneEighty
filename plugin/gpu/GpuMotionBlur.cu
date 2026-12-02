// GPU motion blur. See GpuMotionBlur.h.
//
// Per output frame:
//   1. upload the frame(s) to float BGRA (8-bit converted, float copied as is)
//      and the caller's motion field(s)
//   2. mip chain of each frame (1/2, 1/4, 1/8, box filtered)
//   3. each pixel: average the frame along +/- halfWidth * v; long smears are
//      sampled from a mip level so the cost stays bounded
//   4. download in the input's layout
// The *GpuFlow calls also estimate the motion here, from the uploaded frames
// (DisFlowCuda.cuh), instead of taking it from the caller.

#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>

#include "GpuMotionBlur.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstring>
#include <chrono>
#include <mutex>
#include <string>

namespace oe::gpu
{
namespace
{

// ------------------------------------------------------------ pixel access
// Device images are 4 x float32, B,G,R,A, 0..1 (values above 1 allowed).
__device__ __forceinline__ float4 Load(const char* base, size_t pitch, int x, int y)
{
    return reinterpret_cast<const float4*>(base + (size_t)y * pitch)[x];
}

__device__ __forceinline__ void Store(char* base, size_t pitch, int x, int y, float4 v)
{
    reinterpret_cast<float4*>(base + (size_t)y * pitch)[x] = v;
}

__device__ __forceinline__ float4 Bilinear(const char* base, size_t pitch, int w, int h, float sx, float sy)
{
    sx = fminf(fmaxf(sx, 0.0f), (float)(w - 1));
    sy = fminf(fmaxf(sy, 0.0f), (float)(h - 1));
    const int x0 = min((int)sx, max(0, w - 2)), y0 = min((int)sy, max(0, h - 2));
    const int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    const float fx = sx - x0, fy = sy - y0;
    const float4 a = Load(base, pitch, x0, y0), b = Load(base, pitch, x1, y0);
    const float4 c = Load(base, pitch, x0, y1), d = Load(base, pitch, x1, y1);
    const float w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
    return make_float4(w00 * a.x + w10 * b.x + w01 * c.x + w11 * d.x, w00 * a.y + w10 * b.y + w01 * c.y + w11 * d.y,
                       w00 * a.z + w10 * b.z + w01 * c.z + w11 * d.z, w00 * a.w + w10 * b.w + w01 * c.w + w11 * d.w);
}

// ------------------------------------------------------------------ kernels
// 2x2 box downsample into the next mip level.
__global__ void KDown(const char* src, size_t sp, int sw, int sh, char* dst, size_t dp, int dw, int dh)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh)
        return;
    const int x0 = min(2 * x, sw - 1), x1 = min(2 * x + 1, sw - 1), y0 = min(2 * y, sh - 1), y1 = min(2 * y + 1, sh - 1);
    const float4 a = Load(src, sp, x0, y0), b = Load(src, sp, x1, y0);
    const float4 c = Load(src, sp, x0, y1), d = Load(src, sp, x1, y1);
    Store(dst, dp, x, y,
          make_float4((a.x + b.x + c.x + d.x) * 0.25f, (a.y + b.y + c.y + d.y) * 0.25f,
                      (a.z + b.z + c.z + d.z) * 0.25f, (a.w + b.w + c.w + d.w) * 0.25f));
}

struct Mip
{
    const char* ptr;
    size_t pitch;
    int w, h;
};
struct MipSet
{
    Mip level[4]; // level[0] = the frame itself
    int top;
};

// Motion-field colour: hue = direction, saturation = speed / norm (RGB 0..1).
__device__ float3 VectorColour(float vx, float vy, float norm)
{
    const float sat = fminf(1.0f, sqrtf(vx * vx + vy * vy) / norm);
    float h = atan2f(vy, vx) / 6.2831853f;
    if (h < 0)
        h += 1.0f;
    const float h6 = h * 6.0f;
    const int i = ((int)h6) % 6;
    const float f = h6 - floorf(h6);
    const float p = 1 - sat, q = 1 - sat * f, t = 1 - sat * (1 - f);
    switch (i)
    {
    case 0: return make_float3(1, t, p);
    case 1: return make_float3(q, 1, p);
    case 2: return make_float3(p, 1, t);
    case 3: return make_float3(p, q, 1);
    case 4: return make_float3(t, p, 1);
    default: return make_float3(1, p, q);
    }
}

struct FlowField
{
    const float2* ptr;
    size_t pitch;
    int w, h;
};

// Velocity at full-res pixel (x, y): bilinear from the (coarser) flow grid.
__device__ __forceinline__ float2 SampleFlow(const FlowField& f, int W, int H, int x, int y)
{
    float gx = (x + 0.5f) * ((float)f.w / W) - 0.5f, gy = (y + 0.5f) * ((float)f.h / H) - 0.5f;
    gx = fminf(fmaxf(gx, 0.0f), (float)(f.w - 1));
    gy = fminf(fmaxf(gy, 0.0f), (float)(f.h - 1));
    const int ix = min((int)gx, max(0, f.w - 2)), iy = min((int)gy, max(0, f.h - 2));
    const int ix1 = min(ix + 1, f.w - 1), iy1 = min(iy + 1, f.h - 1);
    const float tx = gx - ix, ty = gy - iy;
    auto F = [&](int a, int b) { return reinterpret_cast<const float2*>(reinterpret_cast<const char*>(f.ptr) + b * f.pitch)[a]; };
    const float2 f00 = F(ix, iy), f10 = F(ix1, iy), f01 = F(ix, iy1), f11 = F(ix1, iy1);
    return make_float2((1 - tx) * (1 - ty) * f00.x + tx * (1 - ty) * f10.x + (1 - tx) * ty * f01.x + tx * ty * f11.x,
                       (1 - tx) * (1 - ty) * f00.y + tx * (1 - ty) * f10.y + (1 - tx) * ty * f01.y + tx * ty * f11.y);
}

// Average of the image along -(c0 +/- hw) * v around (x, y): the shutter
// window [c0-hw, c0+hw] (source-frame units) of a pixel moving with v.
__device__ float4 Gather(const MipSet& mips, int x, int y, float vx, float vy, float hw, float c0, int maxS, float mipT)
{
    const Mip& L0 = mips.level[0];
    const float speed = sqrtf(vx * vx + vy * vy);
    const float smear = 2.0f * hw * speed;
    if (smear <= 1.0f && fabsf(c0) * speed < 0.5f)
        return Load(L0.ptr, L0.pitch, x, y);
    int lvl = 0;
    while (lvl < mips.top && smear / (float)(1 << lvl) > mipT)
        ++lvl;
    const float inv2l = 1.0f / (float)(1 << lvl);
    const int n = min(maxS, max(2, (int)ceilf(smear * inv2l)));
    const Mip& M = mips.level[lvl];
    float4 acc = make_float4(0, 0, 0, 0);
    for (int j = 0; j < n; ++j)
    {
        const float off = c0 + hw * (((j + 0.5f) / n) * 2.0f - 1.0f);
        const float sx = (x - off * vx + 0.5f) * inv2l - 0.5f;
        const float sy = (y - off * vy + 0.5f) * inv2l - 0.5f;
        const float4 p = Bilinear(M.ptr, M.pitch, M.w, M.h, sx, sy);
        acc.x += p.x;
        acc.y += p.y;
        acc.z += p.z;
        acc.w += p.w;
    }
    const float inv = 1.0f / n;
    return make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
}

// ------------------------------------------------------------ layered blur
// Quality Normal's blur (prototype/layered_blur.py, recon_blur). Gather above
// only averages a pixel along its own motion, so a fast object can't streak
// past its own outline. Here the output is the pixel's own blur plus, for the
// share of the shutter during which a clearly faster layer passing over it
// covers it, that layer's colour. Speed stands in for depth (faster = in
// front). Faster layers are found through the fastest motion around each
// pixel: per 16 px tile, then over +/-2 tiles, interpolated between tile
// centres (so blur paths don't step at tile borders).
constexpr int kTile = 16;
constexpr int kTileReach = 2;

struct TileField
{
    const float2* ptr; // tw x th, tightly packed
    int tw, th;
};

__device__ __forceinline__ float Len(float2 v) { return sqrtf(v.x * v.x + v.y * v.y); }

// Fastest motion in each tile (velocity sampled per full-res pixel).
__global__ void KTileMax(FlowField flow, int W, int H, float2* tiles, int tw, int th)
{
    const int tx = blockIdx.x * blockDim.x + threadIdx.x, ty = blockIdx.y * blockDim.y + threadIdx.y;
    if (tx >= tw || ty >= th)
        return;
    float2 best = make_float2(0, 0);
    float bm = -1;
    for (int y = ty * kTile; y < min(H, (ty + 1) * kTile); ++y)
        for (int x = tx * kTile; x < min(W, (tx + 1) * kTile); ++x)
        {
            const float2 v = SampleFlow(flow, W, H, x, y);
            const float m = v.x * v.x + v.y * v.y;
            if (m > bm)
            {
                bm = m;
                best = v;
            }
        }
    tiles[ty * tw + tx] = best;
}

// ... and over the tiles within +/-kTileReach.
__global__ void KNeighbourMax(const float2* tiles, int tw, int th, float2* out)
{
    const int tx = blockIdx.x * blockDim.x + threadIdx.x, ty = blockIdx.y * blockDim.y + threadIdx.y;
    if (tx >= tw || ty >= th)
        return;
    float2 best = tiles[ty * tw + tx];
    float bm = best.x * best.x + best.y * best.y;
    for (int dy = -kTileReach; dy <= kTileReach; ++dy)
        for (int dx = -kTileReach; dx <= kTileReach; ++dx)
        {
            const int x = min(max(tx + dx, 0), tw - 1), y = min(max(ty + dy, 0), th - 1);
            const float2 v = tiles[y * tw + x];
            const float m = v.x * v.x + v.y * v.y;
            if (m > bm)
            {
                bm = m;
                best = v;
            }
        }
    out[ty * tw + tx] = best;
}

// Neighbourhood's fastest motion at pixel (x, y), bilinear between tile centres.
__device__ float2 SampleTiles(const TileField& t, int x, int y)
{
    float gx = (x + 0.5f) / kTile - 0.5f, gy = (y + 0.5f) / kTile - 0.5f;
    gx = fminf(fmaxf(gx, 0.0f), (float)(t.tw - 1));
    gy = fminf(fmaxf(gy, 0.0f), (float)(t.th - 1));
    const int x0 = min((int)gx, max(0, t.tw - 2)), y0 = min((int)gy, max(0, t.th - 2));
    const int x1 = min(x0 + 1, t.tw - 1), y1 = min(y0 + 1, t.th - 1);
    const float fx = gx - x0, fy = gy - y0;
    const float2 a = t.ptr[y0 * t.tw + x0], b = t.ptr[y0 * t.tw + x1], c = t.ptr[y1 * t.tw + x0],
                 d = t.ptr[y1 * t.tw + x1];
    return make_float2((1 - fy) * ((1 - fx) * a.x + fx * b.x) + fy * ((1 - fx) * c.x + fx * d.x),
                       (1 - fy) * ((1 - fx) * a.y + fx * b.y) + fy * ((1 - fx) * c.y + fx * d.y));
}

// Mip level and sample count for a smear of `smear` full-res pixels.
__device__ __forceinline__ int SmearLevel(const MipSet& mips, float smear, float mipT)
{
    int lvl = 0;
    while (lvl < mips.top && smear / (float)(1 << lvl) > mipT)
        ++lvl;
    return lvl;
}

__device__ float4 Layered(const MipSet& mips, const FlowField& flow, const TileField& tiles, int x, int y, float hw,
                          float c0, int maxS, float mipT)
{
    const Mip& L0 = mips.level[0];
    const int W = L0.w, H = L0.h;
    const float2 v = SampleFlow(flow, W, H, x, y);
    const float2 vn = SampleTiles(tiles, x, y);
    const float sp = Len(v), sn = Len(vn);
    const float4 centre = Load(L0.ptr, L0.pitch, x, y);
    if (2.0f * hw * fmaxf(sp, sn) <= 1.0f && fabsf(c0) * fmaxf(sp, sn) < 0.5f)
        return centre;
    constexpr float kSz = 1.5f; // px/frame faster to count as clearly in front
    // per-pixel jitter of the sample times (interleaved gradient noise)
    const float jit = fmodf(52.9829189f * fmodf(0.06711056f * x + 0.00583715f * y, 1.0f), 1.0f);
    const float t0 = c0 - hw, t1 = c0 + hw;

    // the pixel's own blur: along its own path, minus samples of a faster layer
    float4 bacc = make_float4(0, 0, 0, 0);
    float bw = 0;
    {
        const float smear = 2.0f * hw * sp;
        const int lvl = SmearLevel(mips, smear, mipT);
        const float inv2l = 1.0f / (float)(1 << lvl);
        const int n = min(maxS, max(4, (int)ceilf(smear * inv2l)));
        const Mip& M = mips.level[lvl];
        for (int j = 0; j < n; ++j)
        {
            const float t = t0 + (t1 - t0) * (j + jit) / n;
            const float qx = x - t * v.x, qy = y - t * v.y;
            const float2 vq = SampleFlow(flow, W, H, min(max(__float2int_rn(qx), 0), W - 1),
                                         min(max(__float2int_rn(qy), 0), H - 1));
            const float front = fminf(fmaxf(0.5f + (Len(vq) - sp - kSz) / (2 * kSz), 0.0f), 1.0f);
            const float wb = 1.0f - front;
            const float4 c = Bilinear(M.ptr, M.pitch, M.w, M.h, (qx + 0.5f) * inv2l - 0.5f, (qy + 0.5f) * inv2l - 0.5f);
            bacc.x += wb * c.x;
            bacc.y += wb * c.y;
            bacc.z += wb * c.z;
            bacc.w += wb * c.w;
            bw += wb;
        }
    }

    // faster layers passing over the pixel: sampled where an object moving
    // with the neighbourhood's fastest motion would have come from
    float4 facc = make_float4(0, 0, 0, 0);
    float fw = 0;
    if (sn > sp) // (front is 0 unless a sample is faster than the pixel)
    {
        const float smear = 2.0f * hw * sn;
        const int lvl = SmearLevel(mips, smear, mipT);
        const float inv2l = 1.0f / (float)(1 << lvl);
        const int n = min(maxS, max(4, (int)ceilf(smear * inv2l)));
        const Mip& M = mips.level[lvl];
        const float share = fminf(smear, 1.0f) / n; // each sample's share of the shutter
        for (int j = 0; j < n; ++j)
        {
            const float t = t0 + (t1 - t0) * (j + jit) / n;
            const float qx = x - t * vn.x, qy = y - t * vn.y;
            const float2 vq = SampleFlow(flow, W, H, min(max(__float2int_rn(qx), 0), W - 1),
                                         min(max(__float2int_rn(qy), 0), H - 1));
            const float sq = Len(vq);
            const float front = fminf(fmaxf(0.5f + (sq - sp - kSz) / (2 * kSz), 0.0f), 1.0f);
            if (front <= 0.0f)
                continue;
            // does q's own smear reach the pixel within the shutter? (q moving
            // like vn but at its own speed: it gets here at time t * sn / sq)
            const float tq = t * sn / fmaxf(sq, 1e-3f);
            const float cover = fminf(fmaxf(fminf(tq - t0, t1 - tq) * sq + 0.5f, 0.0f), 1.0f);
            const float wf = front * cover * share;
            const float4 c = Bilinear(M.ptr, M.pitch, M.w, M.h, (qx + 0.5f) * inv2l - 0.5f, (qy + 0.5f) * inv2l - 0.5f);
            facc.x += wf * c.x;
            facc.y += wf * c.y;
            facc.z += wf * c.z;
            facc.w += wf * c.w;
            fw += wf;
        }
    }
    const float4 bcol = bw > 1e-3f ? make_float4(bacc.x / bw, bacc.y / bw, bacc.z / bw, bacc.w / bw) : centre;
    if (fw <= 1e-6f)
        return bcol;
    const float alpha = fminf(fw, 1.0f), k = alpha / fw;
    return make_float4(facc.x * k + (1 - alpha) * bcol.x, facc.y * k + (1 - alpha) * bcol.y,
                       facc.z * k + (1 - alpha) * bcol.z, facc.w * k + (1 - alpha) * bcol.w);
}

__device__ float4 VectorPixel(const Mip& L0, int x, int y, float vx, float vy)
{
    const float4 p = Load(L0.ptr, L0.pitch, x, y); // x=B y=G z=R
    const float g = fminf(fmaxf(0.114f * p.x + 0.587f * p.y + 0.299f * p.z, 0.0f), 1.0f);
    const float3 c = VectorColour(vx, vy, fmaxf(4.0f, 0.01f * L0.w));
    const float k = 0.65f * (0.4f + 0.6f * g);
    return make_float4(0.35f * g + k * c.z, 0.35f * g + k * c.y, 0.35f * g + k * c.x, p.w);
}

// Single frame. mode 0: blur, 1: motion-vector view. c0 = output time offset (source frames).
// tiles.ptr set: layered blur (Quality Normal with GPU motion), else Gather.
__global__ void KBlur(MipSet mips, FlowField flow, TileField tiles, char* out, size_t outP, float hw, float c0, int mode,
                      int maxS, float mipT)
{
    const Mip& L0 = mips.level[0];
    const int W = L0.w, H = L0.h;
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H)
        return;
    const float2 v = SampleFlow(flow, W, H, x, y);
    Store(out, outP, x, y,
          mode == 1    ? VectorPixel(L0, x, y, v.x, v.y)
          : tiles.ptr ? Layered(mips, flow, tiles, x, y, hw, c0, maxS, mipT)
                      : Gather(mips, x, y, v.x, v.y, hw, c0, maxS, mipT));
}

// Two-frame interpolation: output time lies a (0..1) of the way from frame A
// to frame B. Blur A at +a and B at -(1-a), each with its own motion, and
// blend by closeness.
__global__ void KBlurPair(MipSet ma, MipSet mb, FlowField fa, FlowField fb, TileField ta, TileField tb, char* out,
                          size_t outP, float hw, float a, int mode, int maxS, float mipT)
{
    const Mip& L0 = ma.level[0];
    const int W = L0.w, H = L0.h;
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H)
        return;
    const float2 va = SampleFlow(fa, W, H, x, y);
    if (mode == 1)
    {
        Store(out, outP, x, y, VectorPixel(L0, x, y, va.x, va.y));
        return;
    }
    float4 r = ta.ptr ? Layered(ma, fa, ta, x, y, hw, a, maxS, mipT) : Gather(ma, x, y, va.x, va.y, hw, a, maxS, mipT);
    if (a > 1e-3f)
    {
        const float2 vb = SampleFlow(fb, W, H, x, y);
        const float4 q = tb.ptr ? Layered(mb, fb, tb, x, y, hw, a - 1.0f, maxS, mipT)
                                : Gather(mb, x, y, vb.x, vb.y, hw, a - 1.0f, maxS, mipT);
        r = make_float4((1 - a) * r.x + a * q.x, (1 - a) * r.y + a * q.y, (1 - a) * r.z + a * q.z,
                        (1 - a) * r.w + a * q.w);
    }
    Store(out, outP, x, y, r);
}

// One time sample of the temporal supersampling (Quality High): warp both frames
// by the sample's field (bilinear from the reduced field grid), blend by its
// mask and add weight * result to acc (first sample: overwrite).
__global__ void KRifeAccum(const char* f0, size_t p0, const char* f1, size_t p1, int W, int H, const float4* flow,
                           size_t flowP, const float* mask, size_t maskP, int aw, int ah, float weight, char* acc,
                           size_t accP, int first, int vectors, float s0, float s1, float odds)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H)
        return;
    float gx = (x + 0.5f) * ((float)aw / W) - 0.5f, gy = (y + 0.5f) * ((float)ah / H) - 0.5f;
    gx = fminf(fmaxf(gx, 0.0f), (float)(aw - 1));
    gy = fminf(fmaxf(gy, 0.0f), (float)(ah - 1));
    const int ix = min((int)gx, max(0, aw - 2)), iy = min((int)gy, max(0, ah - 2));
    const int ix1 = min(ix + 1, aw - 1), iy1 = min(iy + 1, ah - 1);
    const float tx = gx - ix, ty = gy - iy;
    const float w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
    auto F = [&](int a, int b) { return reinterpret_cast<const float4*>(reinterpret_cast<const char*>(flow) + b * flowP)[a]; };
    auto M = [&](int a, int b) { return reinterpret_cast<const float*>(reinterpret_cast<const char*>(mask) + b * maskP)[a]; };
    const float4 q00 = F(ix, iy), q10 = F(ix1, iy), q01 = F(ix, iy1), q11 = F(ix1, iy1);
    float4 f = make_float4(w00 * q00.x + w10 * q10.x + w01 * q01.x + w11 * q11.x,
                           w00 * q00.y + w10 * q10.y + w01 * q01.y + w11 * q11.y,
                           w00 * q00.z + w10 * q10.z + w01 * q01.z + w11 * q11.z,
                           w00 * q00.w + w10 * q10.w + w01 * q01.w + w11 * q11.w);
    float m = fminf(fmaxf(w00 * M(ix, iy) + w10 * M(ix1, iy) + w01 * M(ix, iy1) + w11 * M(ix1, iy1), 0.0f), 1.0f);
    // (TimeSample::scale0 / scale1 / maskOdds: a field reused from a nearby time)
    f.x *= s0;
    f.y *= s0;
    f.z *= s1;
    f.w *= s1;
    if (odds != 1.0f)
        m = m * odds / (m * odds + (1.0f - m));
    const float sx = (float)W / aw, sy = (float)H / ah;
    float4 r;
    if (vectors)
    {
        const Mip L0 = {f0, p0, W, H};
        r = VectorPixel(L0, x, y, -f.x * sx, -f.y * sy);
    }
    else
    {
        const float4 v0 = Bilinear(f0, p0, W, H, x + f.x * sx, y + f.y * sy);
        const float4 v1 = Bilinear(f1, p1, W, H, x + f.z * sx, y + f.w * sy);
        r = make_float4(m * v0.x + (1 - m) * v1.x, m * v0.y + (1 - m) * v1.y, m * v0.z + (1 - m) * v1.z,
                        m * v0.w + (1 - m) * v1.w);
    }
    float4 a = first ? make_float4(0, 0, 0, 0) : Load(acc, accP, x, y);
    Store(acc, accP, x, y,
          make_float4(a.x + weight * r.x, a.y + weight * r.y, a.z + weight * r.z, a.w + weight * r.w));
}

// 8-bit -> float4 (B,G,R,A order internally). argb: source bytes are A,R,G,B.
// A frame as RIFE's input, made on the device (ProcessShutter): the float BGRA
// frame area-averaged to aw x ah (as cv::resize INTER_AREA does on the CPU
// for the ncnn engine), planar R, G, B, clamped to 0..1.
__global__ void KRifeInput(const char* frame, size_t pitch, int W, int H, int aw, int ah, float* dst)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= aw || y >= ah)
        return;
    const float sx = (float)W / aw, sy = (float)H / ah;
    const float x0 = x * sx, x1 = fminf((x + 1) * sx, (float)W), y0 = y * sy, y1 = fminf((y + 1) * sy, (float)H);
    float b = 0, g = 0, r = 0, wsum = 0;
    for (int iy = (int)y0; iy < (int)ceilf(y1) && iy < H; ++iy)
    {
        const float wy = fminf(iy + 1.0f, y1) - fmaxf((float)iy, y0);
        const float4* row = reinterpret_cast<const float4*>(frame + (size_t)iy * pitch);
        for (int ix = (int)x0; ix < (int)ceilf(x1) && ix < W; ++ix)
        {
            const float wgt = wy * (fminf(ix + 1.0f, x1) - fmaxf((float)ix, x0));
            const float4 p = row[ix]; // x=B y=G z=R
            b += wgt * p.x;
            g += wgt * p.y;
            r += wgt * p.z;
            wsum += wgt;
        }
    }
    const float inv = 1.0f / fmaxf(wsum, 1e-12f);
    const size_t n = (size_t)aw * ah, k = (size_t)y * aw + x;
    dst[k] = fminf(fmaxf(r * inv, 0.0f), 1.0f);
    dst[n + k] = fminf(fmaxf(g * inv, 0.0f), 1.0f);
    dst[2 * n + k] = fminf(fmaxf(b * inv, 0.0f), 1.0f);
}

__global__ void KU8ToF4(const unsigned char* src, size_t sp, char* dst, size_t dp, int w, int h, int argb)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const unsigned char* p = src + (size_t)y * sp + 4 * x;
    const float k = 1.0f / 255.0f;
    Store(dst, dp, x, y,
          argb ? make_float4(p[3] * k, p[2] * k, p[1] * k, p[0] * k) : make_float4(p[0] * k, p[1] * k, p[2] * k, p[3] * k));
}

// Float frame copy; with a FlipView on either side it flips the rows.
__global__ void KCopyF4(const char* src, size_t sp, char* dst, size_t dp, int w, int h)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    Store(dst, dp, x, y, Load(src, sp, x, y));
}

__device__ __forceinline__ unsigned char ToU8(float v) { return (unsigned char)(fminf(fmaxf(v, 0.f), 1.f) * 255.f + 0.5f); }

__global__ void KF4ToU8(const char* src, size_t sp, unsigned char* dst, size_t dp, int w, int h, int argb)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const float4 v = Load(src, sp, x, y); // x=B y=G z=R w=A
    unsigned char* p = dst + (size_t)y * dp + 4 * x;
    if (argb)
    {
        p[0] = ToU8(v.w);
        p[1] = ToU8(v.z);
        p[2] = ToU8(v.y);
        p[3] = ToU8(v.x);
    }
    else
    {
        p[0] = ToU8(v.x);
        p[1] = ToU8(v.y);
        p[2] = ToU8(v.z);
        p[3] = ToU8(v.w);
    }
}

inline dim3 Grid(int w, int h, dim3 b) { return dim3((w + b.x - 1) / b.x, (h + b.y - 1) / b.y); }

} // namespace

// Device memory for the engine in use on this thread: through the host
// (HostDevice) while an engine on a host device has it bound, else cudaMalloc.
thread_local HostDevice* tlHost = nullptr;

inline void* DevAlloc(size_t bytes)
{
    if (tlHost)
        return tlHost->Allocate(bytes);
    void* p = nullptr;
    return cudaMalloc(&p, bytes) == cudaSuccess ? p : nullptr;
}

inline void DevFree(void* p)
{
    if (!p)
        return;
    if (tlHost)
        tlHost->Free(p);
    else
        cudaFree(p);
}

// Host frames whose rows run bottom-up in memory: negative row bytes (the
// After Effects API allows them; Premiere 26.3 hands them out on an RTX 5070 Ti,
// with hardware decoding on or off), held as two's complement in
// the size_t row-bytes fields. cudaMemcpy2D takes only positive pitches, so
// such a block is copied from its lowest row as it lies in memory and flipped
// on the GPU: the kernels address rows as base + (size_t)y * pitch, so a view
// from the last row with the pitch negated (FlipView) reads it top-down.
inline bool BottomUp(size_t rowBytes) { return (ptrdiff_t)rowBytes < 0; }
inline size_t AbsPitch(size_t rowBytes) { return BottomUp(rowBytes) ? (size_t)(-(ptrdiff_t)rowBytes) : rowBytes; }
// Lowest address of a host block (its first row in memory).
inline const void* BlockStart(const void* data, size_t rowBytes, int h)
{
    return BottomUp(rowBytes) ? (const char*)data + (ptrdiff_t)(h - 1) * (ptrdiff_t)rowBytes : data;
}
inline void* BlockStart(void* data, size_t rowBytes, int h)
{
    return const_cast<void*>(BlockStart((const void*)data, rowBytes, h));
}

// Fingerprint of a host frame: a 64 x 64 grid of its pixels. Tells a kept
// frame (dis::DisFlow::Bind) from the same source frame with new content,
// e.g. after an effect ahead of this one changed.
inline unsigned long long SampleHash(const HostImage& img)
{
    constexpr int kGrid = 64;
    const size_t bpp = img.isFloat ? 16 : 4;
    unsigned long long h = 0x9E3779B97F4A7C15ull ^ ((unsigned long long)img.width << 32) ^
                           (unsigned long long)img.height ^ (img.isFloat ? 1ull << 63 : 0) ^ (img.argb ? 1ull << 62 : 0);
    for (int j = 0; j < kGrid; ++j)
    {
        const int y = (int)((j + 0.5) * img.height / kGrid);
        // (bottom-up frames: the negative row bytes wrap to the row above, see BottomUp)
        const unsigned char* row = (const unsigned char*)img.data + (size_t)y * img.rowBytes;
        for (int i = 0; i < kGrid; ++i)
        {
            const int x = (int)((i + 0.5) * img.width / kGrid);
            unsigned long long v[2] = {0, 0};
            std::memcpy(v, row + (size_t)x * bpp, bpp);
            h = (h ^ v[0]) * 0xFF51AFD7ED558CCDull;
            h = (h ^ (h >> 29) ^ v[1]) * 0xC4CEB9FE1A85EC53ull;
            h ^= h >> 32;
        }
    }
    return h;
}
} // namespace oe::gpu

#include "DisFlowCuda.cuh"

namespace oe::gpu
{
namespace
{

// ------------------------------------------------------------------ engine
struct DevBuf
{
    void* ptr = nullptr;
    size_t pitch = 0;
    int w = 0, h = 0, elem = 0;
    size_t cap = 0; // bytes allocated
    int oversized = 0;
    // The memory is kept when the new size fits: one session renders several
    // sizes side by side (full frames, 1/2 and 1/4 playback, thumbnails), and
    // a fresh set of buffers at every switch went through the host's
    // allocator each time. Given back once the buffer has been much too big
    // for a while (full-resolution float frames, then a long 1/4 playback).
    bool Ensure(int W, int Hh, int bytesPerPixel)
    {
        const size_t p = ((size_t)W * bytesPerPixel + 511) & ~(size_t)511; // rows 512-byte aligned, as cudaMallocPitch
        const size_t need = p * Hh;
        constexpr int kShrinkAfter = 64;
        if (ptr && need <= cap)
        {
            oversized = need * 4 < cap ? oversized + 1 : 0;
            if (oversized <= kShrinkAfter)
            {
                pitch = p;
                w = W;
                h = Hh;
                elem = bytesPerPixel;
                return true;
            }
        }
        Release();
        ptr = DevAlloc(need);
        if (!ptr)
            return false;
        cap = need;
        pitch = p;
        w = W;
        h = Hh;
        elem = bytesPerPixel;
        return true;
    }
    void Release()
    {
        DevFree(ptr);
        ptr = nullptr;
        w = h = 0;
        cap = 0;
        oversized = 0;
    }
};

// A device image as the kernels take it (rows at p + (size_t)y * pitch).
struct View
{
    char* p;
    size_t pitch;
};

// b read or written upside down: from its last row, the pitch negated (it
// wraps in the kernels' size_t row arithmetic to the row above). See BottomUp.
inline View FlipView(const DevBuf& b)
{
    return {(char*)b.ptr + (size_t)(b.h - 1) * b.pitch, (size_t)(-(ptrdiff_t)b.pitch)};
}

class EngineImpl final : public Engine
{
public:
    ~EngineImpl() override
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (ctx_)
        {
            Bind bind(*this);
            if (!bind.ok)
                return;
            for (DevBuf* b : {&flowA_, &flowB_, &out_, &stageOut_, &stageOutF_, &fieldFlow_, &fieldMask_})
                b->Release();
            for (int i = 0; i < kMaxFrames; ++i)
            {
                frame_[i].Release();
                stage_[i].Release();
            }
            for (auto& m : mipA_)
                m.Release();
            for (auto& m : mipB_)
                m.Release();
            for (auto& e : ev_)
                if (e)
                    cudaEventDestroy(e);
            dis_.Release();
            for (auto* t : {&tilesA_[0], &tilesA_[1], &tilesB_[0], &tilesB_[1]})
                t->Release();
            for (auto& r : rifeIn_)
                r.Release();
        }
        if (ctx_ && !host_)
            cuCtxDestroy(ctx_); // pairs with the cuCtxCreate in Init (a host's context stays the host's)
    }

    std::string Describe() const override { return desc_; }
    bool ScalesSampleFields() const override { return true; }

    // host: work in the host's CUDA context (see HostDevice), else in one of
    // our own on device 0.
    bool Init(HostDevice* host, std::string* err)
    {
        // CUDA 13's cuda.lib loads the driver at runtime: check it exists
        // before the first cu* call.
        const bool driverLoaded = GetModuleHandleA("nvcuda.dll") != nullptr;
        if (!driverLoaded && !LoadLibraryA("nvcuda.dll"))
            return Fail(err, "nvcuda.dll not found (no NVIDIA driver)");
        if (cuInit(0) != CUDA_SUCCESS)
            return Fail(err, "cuInit failed (no NVIDIA driver?)");
        if (host)
        {
            ctx_ = (CUcontext)host->Context();
            host_ = host;
            if (!ctx_)
                return Fail(err, "the host has no CUDA context");
        }
        else
        {
            CUdevice dev = 0;
            if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS)
                return Fail(err, "no CUDA device (no supported NVIDIA GPU?)");
            CUcontext ctx = nullptr;
            if (cuCtxCreate(&ctx, nullptr, 0, dev) != CUDA_SUCCESS || !ctx)
                return Fail(err, "could not create a CUDA context");
            ctx_ = ctx;
            CUcontext dummy;
            cuCtxPopCurrent(&dummy); // created current: used pushed like every call
        }
        Bind bind(*this);
        if (!bind.ok)
            return Fail(err, bind.Error());
        CUdevice dev = 0;
        cuCtxGetDevice(&dev);
        char name[256] = {};
        cuDeviceGetName(name, (int)sizeof(name) - 1, dev);
        bool ok = true;
        for (auto& e : ev_)
            if (ok && cudaEventCreate(&e) != cudaSuccess)
                ok = Fail(err, "CUDA runtime init / cudaEventCreate failed (no supported NVIDIA GPU?)");
        size_t memFree = 0, memTotal = 0;
        cuMemGetInfo(&memFree, &memTotal);
        char buf[512];
        snprintf(buf, sizeof(buf), "CUDA: %s, %s context %p, VRAM free %zu / %zu MB", name,
                 host ? "host's" : "own", (void*)ctx_, memFree >> 20, memTotal >> 20);
        desc_ = buf;
        return ok;
    }

    bool ProcessPair(const HostImage& A, const HostImage& B, double a, const HostFlow& fa, const HostFlow& fb,
                     void* out, size_t outRowBytes, const Settings& s, Stats* stats, std::string* err) override
    {
        if (B.width != A.width || B.height != A.height || B.isFloat != A.isFloat)
            return Fail(err, "frame size/format mismatch");
        std::lock_guard<std::mutex> lock(mu_);
        Bind bind(*this);
        if (!bind.ok)
            return Fail(err, bind.Error());
        bool ok = Upload(A, 0, err) && Upload(B, 1, err) && EnsureOut(A.width, A.height, err) &&
                  UploadFlow(fa, flowA_, err) && UploadFlow(fb, flowB_, err);
        if (ok)
        {
            cudaEventRecord(ev_[0], nullptr);
            cudaEventRecord(ev_[2], nullptr);
            ok = BlurPair(a, s, err) && Finish(stats, err);
        }
        ok = ok && Download(out, outRowBytes, A.argb, A.isFloat, err);
        return ok;
    }

    bool Process(const HostImage& cur, const HostFlow& v, void* out, size_t outRowBytes, const Settings& s,
                 Stats* stats, std::string* err) override
    {
        std::lock_guard<std::mutex> lock(mu_);
        Bind bind(*this);
        if (!bind.ok)
            return Fail(err, bind.Error());
        bool ok = Upload(cur, 0, err) && EnsureOut(cur.width, cur.height, err) && UploadFlow(v, flowA_, err);
        if (ok)
        {
            cudaEventRecord(ev_[0], nullptr);
            cudaEventRecord(ev_[2], nullptr);
            ok = BlurSingle(s, err) && Finish(stats, err);
        }
        ok = ok && Download(out, outRowBytes, cur.argb, cur.isFloat, err);
        return ok;
    }

    bool ProcessSamples(const HostImage* frames, int nFrames, const TimeSample* samples, int nSamples, void* out,
                        size_t outRowBytes, bool showVectors, Stats* stats, std::string* err) override
    {
        if (nFrames < 1 || nFrames > kMaxFrames || nSamples < 1)
            return Fail(err, "bad sample setup");
        for (int i = 1; i < nFrames; ++i)
            if (frames[i].width != frames[0].width || frames[i].height != frames[0].height ||
                frames[i].isFloat != frames[0].isFloat)
                return Fail(err, "frame size/format mismatch");
        std::lock_guard<std::mutex> lock(mu_);
        Bind bind(*this);
        if (!bind.ok)
            return Fail(err, bind.Error());
        const int W = frames[0].width, H = frames[0].height;
        bool ok = EnsureOut(W, H, err);
        for (int i = 0; i < nFrames && ok; ++i)
            ok = Upload(frames[i], i, err);
        if (ok)
        {
            cudaEventRecord(ev_[0], nullptr);
            cudaEventRecord(ev_[2], nullptr);
        }
        const dim3 b(16, 16), g = Grid(W, H, b);
        const void* upFlow = nullptr; // the field now on the GPU
        const void* upMask = nullptr;
        for (int i = 0; i < nSamples && ok; ++i)
        {
            const TimeSample& s = samples[i];
            const HostField& f = s.field;
            if (s.frame0 < 0 || s.frame0 >= nFrames || s.frame1 < 0 || s.frame1 >= nFrames || !f.flow || !f.mask ||
                f.width < 2 || f.height < 2)
            {
                ok = Fail(err, "bad time sample");
                break;
            }
            ok = fieldFlow_.Ensure(f.width, f.height, 16) && fieldMask_.Ensure(f.width, f.height, 4);
            if (!ok)
            {
                Fail(err, "out of GPU memory (field)");
                break;
            }
            cudaError_t ue = cudaSuccess;
            if (f.flow != upFlow || f.mask != upMask)
            {
                ue = cudaMemcpy2D(fieldFlow_.ptr, fieldFlow_.pitch, f.flow, f.flowRowBytes, (size_t)f.width * 16,
                                  f.height, cudaMemcpyHostToDevice);
                if (ue == cudaSuccess)
                    ue = cudaMemcpy2D(fieldMask_.ptr, fieldMask_.pitch, f.mask, f.maskRowBytes, (size_t)f.width * 4,
                                      f.height, cudaMemcpyHostToDevice);
                upFlow = f.flow;
                upMask = f.mask;
            }
            ok = ue == cudaSuccess;
            if (!ok)
            {
                FailCuda(err, "field upload failed", ue);
                break;
            }
            const DevBuf& a = frame_[s.frame0];
            const DevBuf& c = frame_[s.frame1];
            KRifeAccum<<<g, b>>>((const char*)a.ptr, a.pitch, (const char*)c.ptr, c.pitch, W, H,
                                 (const float4*)fieldFlow_.ptr, fieldFlow_.pitch, (const float*)fieldMask_.ptr,
                                 fieldMask_.pitch, f.width, f.height, showVectors ? 1.0f : s.weight, (char*)out_.ptr,
                                 out_.pitch, i == 0 ? 1 : 0, showVectors ? 1 : 0, s.scale0, s.scale1, s.maskOdds);
            if (showVectors)
                break;
        }
        ok = ok && Finish(stats, err);
        ok = ok && Download(out, outRowBytes, frames[0].argb, frames[0].isFloat, err);
        return ok;
    }

    // The engine's device memory, for a FieldSource while ProcessShutter calls it.
    struct BoundMemory final : DeviceMemory
    {
        void* Alloc(size_t bytes) override { return DevAlloc(bytes); }
        void Free(void* p) override { DevFree(p); }
    };

    bool ProcessShutter(const HostImage* frames, int nFrames, const TimeSample* samples, int nSamples, int aw, int ah,
                        FieldSource& src, void* out, size_t outRowBytes, bool showVectors, Stats* stats,
                        std::string* err) override
    {
        if (nFrames < 1 || nFrames > kMaxFrames || nSamples < 1 || aw < 2 || ah < 2)
            return Fail(err, "bad sample setup");
        for (int i = 1; i < nFrames; ++i)
            if (frames[i].width != frames[0].width || frames[i].height != frames[0].height ||
                frames[i].isFloat != frames[0].isFloat)
                return Fail(err, "frame size/format mismatch");
        using WallClock = std::chrono::steady_clock;
        std::lock_guard<std::mutex> lock(mu_);
        Bind bind(*this);
        if (!bind.ok)
            return Fail(err, bind.Error());
        const int W = frames[0].width, H = frames[0].height;
        bool ok = EnsureOut(W, H, err);
        const dim3 b(16, 16), g = Grid(W, H, b);
        // the frames, and each as RIFE's input at the analysis size
        for (int i = 0; i < nFrames && ok; ++i)
        {
            ok = Upload(frames[i], i, err);
            if (ok && !rifeIn_[i].Ensure((size_t)3 * aw * ah))
                ok = Fail(err, "out of GPU memory (RIFE input)");
            if (ok)
                KRifeInput<<<Grid(aw, ah, b), b>>>((const char*)frame_[i].ptr, frame_[i].pitch, W, H, aw, ah,
                                                   rifeIn_[i].p);
        }
        if (ok)
        {
            cudaEventRecord(ev_[0], nullptr);
            cudaEventRecord(ev_[2], nullptr);
        }
        BoundMemory mem;
        DeviceField field;
        double fieldMs = 0;
        for (int i = 0; i < nSamples && ok; ++i)
        {
            const TimeSample& s = samples[i];
            if (s.frame0 < 0 || s.frame0 >= nFrames || s.frame1 < 0 || s.frame1 >= nFrames)
            {
                ok = Fail(err, "bad time sample");
                break;
            }
            if (i == 0 || s.frame0 != samples[i - 1].frame0 || s.frame1 != samples[i - 1].frame1 ||
                s.passTime != samples[i - 1].passTime)
            {
                // a new network pass: everything queued so far (its input, the
                // warps reading the previous field) finishes first
                cudaStreamSynchronize(nullptr);
                const auto t0 = WallClock::now();
                ok = src.Field(rifeIn_[s.frame0].p, rifeIn_[s.frame1].p, aw, ah, s.passTime, mem, &field, err);
                fieldMs += std::chrono::duration<double, std::milli>(WallClock::now() - t0).count();
                if (ok && (!field.flow || !field.mask || field.width < 2 || field.height < 2))
                    ok = Fail(err, "no field from the source");
                if (!ok)
                    break;
            }
            const DevBuf& a = frame_[s.frame0];
            const DevBuf& c = frame_[s.frame1];
            KRifeAccum<<<g, b>>>((const char*)a.ptr, a.pitch, (const char*)c.ptr, c.pitch, W, H,
                                 (const float4*)field.flow, field.flowRowBytes, (const float*)field.mask,
                                 field.maskRowBytes, field.width, field.height, showVectors ? 1.0f : s.weight,
                                 (char*)out_.ptr, out_.pitch, i == 0 ? 1 : 0, showVectors ? 1 : 0, s.scale0, s.scale1,
                                 s.maskOdds);
            if (showVectors)
                break;
        }
        ok = ok && Finish(stats, err);
        if (ok && stats)
            stats->flowMs = fieldMs; // (wall clock; gpuMs spans it)
        ok = ok && Download(out, outRowBytes, frames[0].argb, frames[0].isFloat, err);
        return ok;
    }

    bool ProcessPairGpuFlow(const HostImage* prev, const HostImage& A, const HostImage& B, const HostImage* next,
                            double a, const FlowSettings& fs, void* out, size_t outRowBytes, const Settings& s,
                            Stats* stats, std::string* err) override
    {
        for (const HostImage* o : {&B, prev, next})
            if (o && (o->width != A.width || o->height != A.height || o->isFloat != A.isFloat))
                return Fail(err, "frame size/format mismatch");
        std::lock_guard<std::mutex> lock(mu_);
        Bind bind(*this);
        if (!bind.ok)
            return Fail(err, bind.Error());
        // slots: 0 = A, 1 = B, 2 = before A, 3 = after B (two-sided motion only).
        // Only the frames the blur reads have to be on the GPU in full: A, and
        // B between source frames. The others feed the motion alone, at the
        // analysis size, and one that an earlier call already prepared (the
        // frame after this output's B is a later output's A) is used from there
        // instead of uploaded again: a UHD frame is 33 MB, 133 MB in float.
        const bool useB = a > 1e-3;
        const bool haveP = fs.twoSided && prev, haveN = fs.twoSided && next && useB;
        const int W = A.width, H = A.height;
        const HostImage* img[4] = {&A, &B, haveP ? prev : nullptr, haveN ? next : nullptr};
        const bool blurred[4] = {true, useB, false, false};
        unsigned long long hash[4] = {};
        bool kept[4] = {};
        bool ok = EnsureOut(W, H, err) && SetupFlow(W, H, fs, err);
        dis_.BeginCall();
        int reused = 0;
        for (int i = 0; i < 4 && ok; ++i)
        {
            if (!img[i])
                continue;
            hash[i] = img[i]->id ? SampleHash(*img[i]) : 0;
            kept[i] = !blurred[i] && dis_.Bind(i, img[i]->id, hash[i], W, H);
            reused += kept[i] ? 1 : 0;
            ok = kept[i] || Upload(*img[i], i, err);
        }
        if (ok)
        {
            cudaEventRecord(ev_[0], nullptr);
            for (int i = 0; i < 4 && ok; ++i)
                if (img[i] && !kept[i])
                    ok = dis_.Prepare(i, (const char*)frame_[i].ptr, frame_[i].pitch, W, H, img[i]->id, hash[i], err);
            // every motion estimate of this frame in one batch (four to six of them)
            if (fs.twoSided)
            {
                dis_.WantTwoSided(0, 1, haveP ? 2 : -1);
                if (useB)
                    dis_.WantTwoSided(1, haveN ? 3 : -1, 0);
            }
            else
            {
                dis_.Want(0, 1);
                dis_.Want(1, 0);
            }
            if (ok && fs.twoSided)
                // A's and B's motion forward in time, each from both its neighbours
                ok = dis_.ComputeTwoSided(0, 1, haveP ? 2 : -1, fs.refineEdges, 1.0f, (char*)flowA_.ptr, flowA_.pitch,
                                          err) &&
                     (!useB || dis_.ComputeTwoSided(1, haveN ? 3 : -1, 0, fs.refineEdges, 1.0f, (char*)flowB_.ptr,
                                                    flowB_.pitch, err));
            else if (ok)
                // A's motion forward (A->B) and B's motion forward (minus B->A)
                ok = dis_.Compute(0, 1, fs.refineEdges, 1.0f, false, (char*)flowA_.ptr, flowA_.pitch, err) &&
                     dis_.Compute(1, 0, fs.refineEdges, -1.0f, false, (char*)flowB_.ptr, flowB_.pitch, err);
            cudaEventRecord(ev_[2], nullptr);
            ok = ok && BlurPair(a, s, err) && Finish(stats, err);
        }
        ok = ok && Download(out, outRowBytes, A.argb, A.isFloat, err);
        if (!ok)
            dis_.Forget();
        if (stats)
            stats->framesReused = reused;
        return ok;
    }

    bool ProcessGpuFlow(const HostImage* prev, const HostImage& cur, const HostImage* next, const FlowSettings& fs,
                        void* out, size_t outRowBytes, const Settings& s, Stats* stats, std::string* err) override
    {
        for (const HostImage* o : {prev, next})
            if (o && (o->width != cur.width || o->height != cur.height || o->isFloat != cur.isFloat))
                return Fail(err, "frame size/format mismatch");
        using WallClock = std::chrono::steady_clock;
        auto ms = [](WallClock::time_point a, WallClock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const auto w0 = WallClock::now();
        std::lock_guard<std::mutex> lock(mu_);
        const auto w1 = WallClock::now();
        Bind bind(*this);
        if (!bind.ok)
            return Fail(err, bind.Error());
        const auto w2 = WallClock::now();
        // slots: 0 = cur, 1 = next, 2 = prev. The neighbours feed the motion
        // alone: kept from an earlier call, they aren't uploaded (see ProcessPairGpuFlow).
        const int W = cur.width, H = cur.height;
        const HostImage* img[3] = {&cur, next, prev};
        unsigned long long hash[3] = {};
        bool kept[3] = {};
        bool ok = EnsureOut(W, H, err) && SetupFlow(W, H, fs, err);
        dis_.BeginCall();
        int reused = 0;
        for (int i = 0; i < 3 && ok; ++i)
        {
            if (!img[i])
                continue;
            hash[i] = img[i]->id ? SampleHash(*img[i]) : 0;
            kept[i] = i > 0 && dis_.Bind(i, img[i]->id, hash[i], W, H);
            reused += kept[i] ? 1 : 0;
            ok = kept[i] || Upload(*img[i], i, err);
        }
        if (ok)
            cudaStreamSynchronize(nullptr); // (uploads timed on their own)
        const auto w3 = WallClock::now();
        if (ok)
        {
            cudaEventRecord(ev_[0], nullptr);
            for (int i = 0; i < 3 && ok; ++i)
                if (img[i] && !kept[i])
                    ok = dis_.Prepare(i, (const char*)frame_[i].ptr, frame_[i].pitch, W, H, img[i]->id, hash[i], err);
            // velocity: mean of (cur->next) and -(cur->prev), whichever exist
            // (two-sided: each side weighted by its forward/backward check)
            const float k = next && prev ? 0.5f : 1.0f;
            if (fs.twoSided)
                dis_.WantTwoSided(0, next ? 1 : -1, prev ? 2 : -1);
            else
            {
                if (next)
                    dis_.Want(0, 1);
                if (prev)
                    dis_.Want(0, 2);
            }
            if (ok && !next && !prev)
                cudaMemset2DAsync(flowA_.ptr, flowA_.pitch, 0, (size_t)flowA_.w * sizeof(float2), flowA_.h);
            else if (ok && fs.twoSided)
                ok = dis_.ComputeTwoSided(0, next ? 1 : -1, prev ? 2 : -1, fs.refineEdges, 1.0f, (char*)flowA_.ptr,
                                          flowA_.pitch, err);
            else if (ok && next)
                ok = dis_.Compute(0, 1, fs.refineEdges, k, false, (char*)flowA_.ptr, flowA_.pitch, err);
            if (ok && prev && !fs.twoSided)
                ok = dis_.Compute(0, 2, fs.refineEdges, -k, next != nullptr, (char*)flowA_.ptr, flowA_.pitch, err);
            cudaEventRecord(ev_[2], nullptr);
            ok = ok && BlurSingle(s, err) && Finish(stats, err);
        }
        const auto w4 = WallClock::now();
        ok = ok && Download(out, outRowBytes, cur.argb, cur.isFloat, err);
        if (stats)
        {
            stats->lockMs = ms(w0, w1);
            stats->acquireMs = ms(w1, w2);
            stats->uploadMs = ms(w2, w3);
            stats->downloadMs = ms(w4, WallClock::now());
            stats->framesReused = reused;
        }
        if (!ok)
            dis_.Forget();
        return ok;
    }

    bool EstimateFlowPairGpu(const HostImage& A, const HostImage& B, const FlowSettings& fs, float* fab, float* fba,
                             int* fw, int* fh, Stats* stats, std::string* err) override
    {
        if (B.width != A.width || B.height != A.height || B.isFloat != A.isFloat)
            return Fail(err, "frame size/format mismatch");
        std::lock_guard<std::mutex> lock(mu_);
        Bind bind(*this);
        if (!bind.ok)
            return Fail(err, bind.Error());
        bool ok = Upload(A, 0, err) && Upload(B, 1, err) && SetupFlow(A.width, A.height, fs, err);
        dis_.BeginCall();
        if (ok)
        {
            cudaEventRecord(ev_[0], nullptr);
            ok = dis_.Prepare(0, (const char*)frame_[0].ptr, frame_[0].pitch, A.width, A.height, 0, 0, err) &&
                 dis_.Prepare(1, (const char*)frame_[1].ptr, frame_[1].pitch, A.width, A.height, 0, 0, err);
            dis_.Want(0, 1);
            dis_.Want(1, 0);
            ok = ok && dis_.Compute(0, 1, fs.refineEdges, 1.0f, false, (char*)flowA_.ptr, flowA_.pitch, err) &&
                 dis_.Compute(1, 0, fs.refineEdges, 1.0f, false, (char*)flowB_.ptr, flowB_.pitch, err);
            cudaEventRecord(ev_[2], nullptr);
            ok = ok && Finish(stats, err);
        }
        if (ok)
        {
            const size_t row = (size_t)flowA_.w * sizeof(float2);
            ok = (cudaMemcpy2D(fab, row, flowA_.ptr, flowA_.pitch, row, flowA_.h, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy2D(fba, row, flowB_.ptr, flowB_.pitch, row, flowB_.h, cudaMemcpyDeviceToHost) == cudaSuccess) ||
                 Fail(err, "flow download failed");
            *fw = flowA_.w;
            *fh = flowA_.h;
        }
        return ok;
    }

private:
    static constexpr int kMaxFrames = 4;

    // Analysis size / pyramid for this frame size, and flow buffers to match.
    bool SetupFlow(int W, int H, const FlowSettings& fs, std::string* err)
    {
        if (!dis_.Setup(W, H, fs.flowWidth, fs.preset))
            return Fail(err, "frame too small for GPU motion");
        if (!flowA_.Ensure(dis_.Fw(), dis_.Fh(), sizeof(float2)) || !flowB_.Ensure(dis_.Fw(), dis_.Fh(), sizeof(float2)))
            return Fail(err, "out of GPU memory (flow)");
        return true;
    }

    // Two-frame blur of frame_[0] / frame_[1] with flowA_ / flowB_ into out_.
    bool BlurPair(double a, const Settings& s, std::string* err)
    {
        // (on a source frame the kernel reads A alone: B needn't be on the GPU, see ProcessPairGpuFlow)
        MipSet ma = {}, mb = {};
        if (!BuildMips(frame_[0], mipA_, s, &ma, err) || (a > 1e-3 && !BuildMips(frame_[1], mipB_, s, &mb, err)))
            return false;
        TileField ta = {}, tb = {};
        if (s.layered && !s.showVectors &&
            (!BuildTiles(flowA_, tilesA_, &ta, err) || (a > 1e-3 && !BuildTiles(flowB_, tilesB_, &tb, err))))
            return false;
        const dim3 b(16, 16), g = Grid(out_.w, out_.h, b);
        KBlurPair<<<g, b>>>(ma, mb, Field(flowA_), Field(flowB_), ta, tb, (char*)out_.ptr, out_.pitch,
                            (float)std::max(0.0, s.halfWidth), (float)std::clamp(a, 0.0, 1.0), s.showVectors ? 1 : 0,
                            std::max(2, s.maxSamples), (float)std::max(1, s.mipThreshold));
        return true;
    }

    // Single-frame blur of frame_[0] with flowA_ into out_.
    bool BlurSingle(const Settings& s, std::string* err)
    {
        MipSet ms = {};
        if (!BuildMips(frame_[0], mipA_, s, &ms, err))
            return false;
        TileField ts = {};
        if (s.layered && !s.showVectors && !BuildTiles(flowA_, tilesA_, &ts, err))
            return false;
        const dim3 b(16, 16), g = Grid(out_.w, out_.h, b);
        KBlur<<<g, b>>>(ms, Field(flowA_), ts, (char*)out_.ptr, out_.pitch, (float)std::max(0.0, s.halfWidth),
                        (float)s.centerOffset, s.showVectors ? 1 : 0, std::max(2, s.maxSamples),
                        (float)std::max(1, s.mipThreshold));
        return true;
    }

    // Fastest motion per tile and around it (layered blur), for the output size.
    bool BuildTiles(const DevBuf& flow, dis::Buf<float2>* bufs, TileField* tf, std::string* err)
    {
        const int W = out_.w, H = out_.h, tw = (W + kTile - 1) / kTile, th = (H + kTile - 1) / kTile;
        if (!bufs[0].Ensure((size_t)tw * th) || !bufs[1].Ensure((size_t)tw * th))
            return Fail(err, "out of GPU memory (tiles)");
        const dim3 b(16, 16);
        KTileMax<<<Grid(tw, th, b), b>>>(Field(flow), W, H, bufs[0].p, tw, th);
        KNeighbourMax<<<Grid(tw, th, b), b>>>(bufs[0].p, tw, th, bufs[1].p);
        *tf = {bufs[1].p, tw, th};
        return true;
    }

    static bool Fail(std::string* err, const char* msg)
    {
        if (err)
            *err = msg;
        return false;
    }

    // As Fail, with the CUDA error appended. A copy also reports an error left
    // by an earlier kernel launch, so this names whatever went wrong first.
    static bool FailCuda(std::string* err, const char* msg, cudaError_t e)
    {
        if (err)
            *err = std::string(msg) + " (" + cudaGetErrorName(e) + ": " + cudaGetErrorString(e) + ")";
        return false;
    }

    static FlowField Field(const DevBuf& f) { return {(const float2*)f.ptr, f.pitch, f.w, f.h}; }

    // Host frame -> float device frame in frame_[slot].
    bool Upload(const HostImage& img, int slot, std::string* err)
    {
        if (!img.data || img.width <= 0 || img.height <= 0)
            return Fail(err, "empty host image");
        DevBuf& f = frame_[slot];
        if (!f.Ensure(img.width, img.height, 16))
            return Fail(err, "out of GPU memory (upload)");
        // Bottom-up host rows (see BottomUp): the block goes up as it lies in
        // memory and is flipped on the GPU, reading the staging copy through
        // FlipView.
        const bool flip = BottomUp(img.rowBytes);
        const void* src = BlockStart(img.data, img.rowBytes, img.height);
        const size_t srcPitch = AbsPitch(img.rowBytes);
        const dim3 b(16, 16);
        if (img.isFloat) // already float BGRA: straight copy, nothing clamped or quantised
        {
            DevBuf& dst = flip ? stage_[slot] : f;
            if (flip && !dst.Ensure(img.width, img.height, 16))
                return Fail(err, "out of GPU memory (upload)");
            if (const cudaError_t e = cudaMemcpy2D(dst.ptr, dst.pitch, src, srcPitch, (size_t)img.width * 16,
                                                   img.height, cudaMemcpyHostToDevice);
                e != cudaSuccess)
                return FailCuda(err, "upload failed", e);
            if (flip)
            {
                const View v = FlipView(dst);
                KCopyF4<<<Grid(img.width, img.height, b), b>>>(v.p, v.pitch, (char*)f.ptr, f.pitch, img.width,
                                                               img.height);
            }
            return true;
        }
        if (!stage_[slot].Ensure(img.width, img.height, 4))
            return Fail(err, "out of GPU memory (upload)");
        if (const cudaError_t e = cudaMemcpy2D(stage_[slot].ptr, stage_[slot].pitch, src, srcPitch,
                                               (size_t)img.width * 4, img.height, cudaMemcpyHostToDevice);
            e != cudaSuccess)
            return FailCuda(err, "upload failed", e);
        const View v = flip ? FlipView(stage_[slot]) : View{(char*)stage_[slot].ptr, stage_[slot].pitch};
        KU8ToF4<<<Grid(img.width, img.height, b), b>>>((const unsigned char*)v.p, v.pitch, (char*)f.ptr, f.pitch,
                                                        img.width, img.height, img.argb ? 1 : 0);
        return true;
    }

    bool UploadFlow(const HostFlow& f, DevBuf& dst, std::string* err)
    {
        if (!f.data || f.width <= 0 || f.height <= 0)
            return Fail(err, "empty flow");
        if (!dst.Ensure(f.width, f.height, sizeof(float2)))
            return Fail(err, "out of GPU memory (flow)");
        if (const cudaError_t e = cudaMemcpy2D(dst.ptr, dst.pitch, f.data, f.rowBytes, (size_t)f.width * sizeof(float2),
                                               f.height, cudaMemcpyHostToDevice);
            e != cudaSuccess)
            return FailCuda(err, "flow upload failed", e);
        return true;
    }

    bool EnsureOut(int w, int h, std::string* err)
    {
        if (!out_.Ensure(w, h, 16) || !stageOut_.Ensure(w, h, 4))
            return Fail(err, "out of GPU memory (output)");
        return true;
    }

    bool Download(void* out, size_t outRowBytes, bool argb, bool isFloat, std::string* err)
    {
        // Bottom-up host rows (see BottomUp): written flipped into a staging
        // buffer on the GPU, which then goes down as one block.
        const bool flip = BottomUp(outRowBytes);
        void* dst = BlockStart(out, outRowBytes, out_.h);
        const size_t dstPitch = AbsPitch(outRowBytes);
        const dim3 b(16, 16);
        if (isFloat)
        {
            const DevBuf* src = &out_;
            if (flip)
            {
                if (!stageOutF_.Ensure(out_.w, out_.h, 16))
                    return Fail(err, "out of GPU memory (output)");
                const View v = FlipView(stageOutF_);
                KCopyF4<<<Grid(out_.w, out_.h, b), b>>>((const char*)out_.ptr, out_.pitch, v.p, v.pitch, out_.w,
                                                        out_.h);
                src = &stageOutF_;
            }
            if (const cudaError_t e = cudaMemcpy2D(dst, dstPitch, src->ptr, src->pitch, (size_t)out_.w * 16, out_.h,
                                                   cudaMemcpyDeviceToHost);
                e != cudaSuccess)
                return FailCuda(err, "download failed", e);
            return true;
        }
        const View v = flip ? FlipView(stageOut_) : View{(char*)stageOut_.ptr, stageOut_.pitch};
        KF4ToU8<<<Grid(out_.w, out_.h, b), b>>>((const char*)out_.ptr, out_.pitch, (unsigned char*)v.p, v.pitch,
                                                out_.w, out_.h, argb ? 1 : 0);
        if (const cudaError_t e = cudaMemcpy2D(dst, dstPitch, stageOut_.ptr, stageOut_.pitch, (size_t)out_.w * 4,
                                               out_.h, cudaMemcpyDeviceToHost);
            e != cudaSuccess)
            return FailCuda(err, "download failed", e);
        return true;
    }

    // Mip chain of f into bufs (level 0 = f itself).
    bool BuildMips(const DevBuf& f, DevBuf* bufs, const Settings& s, MipSet* ms, std::string* err)
    {
        const dim3 b(16, 16);
        *ms = {};
        ms->level[0] = {(const char*)f.ptr, f.pitch, f.w, f.h};
        ms->top = 0;
        if (s.mipThreshold <= 0)
            return true;
        for (int l = 1; l <= std::min(3, s.maxMipLevel); ++l)
        {
            const Mip& src = ms->level[l - 1];
            if (src.w < 4 || src.h < 4)
                break;
            const int dw = (src.w + 1) / 2, dh = (src.h + 1) / 2;
            if (!bufs[l - 1].Ensure(dw, dh, 16))
                return Fail(err, "out of GPU memory (mips)");
            KDown<<<Grid(dw, dh, b), b>>>(src.ptr, src.pitch, src.w, src.h, (char*)bufs[l - 1].ptr, bufs[l - 1].pitch,
                                          dw, dh);
            ms->level[l] = {(const char*)bufs[l - 1].ptr, bufs[l - 1].pitch, dw, dh};
            ms->top = l;
        }
        return true;
    }

    bool Finish(Stats* stats, std::string* err)
    {
        cudaEventRecord(ev_[1], nullptr);
        const cudaError_t e = cudaEventSynchronize(ev_[1]);
        const cudaError_t le = cudaGetLastError();
        if (e != cudaSuccess || le != cudaSuccess)
        {
            if (err)
                *err = std::string("CUDA error: ") + cudaGetErrorString(e != cudaSuccess ? e : le);
            return false;
        }
        if (stats)
        {
            float t = 0, tf = 0;
            cudaEventElapsedTime(&t, ev_[0], ev_[1]);
            cudaEventElapsedTime(&tf, ev_[0], ev_[2]);
            stats->gpuMs = t;
            stats->flowMs = tf;
        }
        return true;
    }

    // For the length of a call: the host's exclusive access to the device (on
    // a host device), our context pushed on this thread, device memory from
    // the host. Every call is synchronous, so nothing of ours is still running
    // on the GPU when the host gets the device back.
    struct Bind
    {
        EngineImpl& e;
        bool ok = false;
        bool acquired = false;
        explicit Bind(EngineImpl& eng) : e(eng)
        {
            if (e.host_ && !(acquired = e.host_->Acquire()))
                return;
            if (cuCtxPushCurrent(e.ctx_) != CUDA_SUCCESS)
                return;
            tlHost = e.host_;
            ok = true;
        }
        ~Bind()
        {
            if (ok)
            {
                tlHost = nullptr;
                CUcontext dummy;
                cuCtxPopCurrent(&dummy);
            }
            if (acquired)
                e.host_->Release();
        }
        const char* Error() const
        {
            return e.host_ && !acquired ? "no exclusive access to the host's GPU" : "cuCtxPushCurrent failed";
        }
    };

    std::mutex mu_;
    CUcontext ctx_ = nullptr;    // the host's context, or our own on device 0; used only pushed
    HostDevice* host_ = nullptr; // set: ctx_ is the host's (see HostDevice)
    std::string desc_;           // device and context, for the log
    DevBuf frame_[kMaxFrames], out_, stage_[kMaxFrames], stageOut_; // float frames, output, 8-bit staging
    DevBuf stageOutF_; // float output staging, for bottom-up host rows only (see BottomUp)
    DevBuf fieldFlow_, fieldMask_;                                   // Quality High: one sample's field
    dis::Buf<float> rifeIn_[kMaxFrames];                             // ProcessShutter: the frames as RIFE's input
    DevBuf flowA_, flowB_, mipA_[3], mipB_[3];
    dis::Buf<float2> tilesA_[2], tilesB_[2]; // layered blur: tile max, neighbourhood max
    cudaEvent_t ev_[3] = {}; // start, end, end of motion estimation
    dis::DisFlow dis_;       // GPU motion (the *GpuFlow calls)
};

} // namespace

std::unique_ptr<Engine> Engine::Create(std::string* err)
{
    auto e = std::make_unique<EngineImpl>();
    if (!e->Init(nullptr, err))
        return nullptr;
    return e;
}

std::unique_ptr<Engine> Engine::CreateOnHostDevice(HostDevice* dev, std::string* err)
{
    auto e = std::make_unique<EngineImpl>();
    if (!e->Init(dev, err))
        return nullptr;
    return e;
}

} // namespace oe::gpu
