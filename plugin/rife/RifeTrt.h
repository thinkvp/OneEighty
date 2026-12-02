#pragma once
// EXPERIMENT (Windows / NVIDIA RTX): RIFE run with NVIDIA TensorRT for RTX
// instead of ncnn on Vulkan. Same network (v4.6), reworked to take the two
// frames and the time as a number and to return the motion and the blend
// mask (deps/make_rife_trt_models.py). It works on the GPU engine's
// own device, in its CUDA context (gpu::FieldSource): no transfers, and no
// second context or Vulkan device in the host. The network runs in 16-bit
// (a 32-bit model looked the same and was dropped). No timings here or
// anywhere in this repository: NVIDIA's licence for TensorRT for RTX doesn't
// allow publishing performance figures.
// Built in only when the TensorRT for RTX SDK is under deps/tensorrt-rtx
// (OE_TRT); in the effect it is the Advanced "High engine" choice and needs
// its files in <plugin folder>/tensorrt-rtx.

#include "RifeFlow.h"

#include <filesystem>
#include <memory>
#include <string>

namespace oe::rife
{

// model: a prebuilt TensorRT engine (.engine, made from the reworked model
// by NVIDIA's tensorrt_rtx.exe: build.bat does it) or the reworked model
// itself (.onnx; then the engine is built first, which needs TensorRT's ONNX
// parser DLL too). TensorRT loads it and compiles it for this GPU inside the
// first frame's render, with the GPU engine's context current. TensorRT's
// DLLs (linked delay-loaded, so a binary still starts without them) are
// loaded from the model's folder. Returns nullptr and sets *err when the
// model or a DLL is missing.
std::unique_ptr<Engine> CreateTrt(const std::filesystem::path& model, std::string* err);

// The same from <plugin folder>/tensorrt-rtx (rife46_fields_fp16.engine and the runtime DLL).
std::unique_ptr<Engine> CreateTrtNextToPlugin(std::string* err);

} // namespace oe::rife
