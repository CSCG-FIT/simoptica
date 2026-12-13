// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "simoptica/renderer.hpp"
#include "simoptica/rhi/backend_runtime.hpp"

namespace py = pybind11;

namespace {

enum DLDeviceType : int32_t {
  kDLCPU = 1,
  kDLCUDA = 2,
};
struct DLDevice {
  DLDeviceType device_type;
  int32_t device_id;
};
struct DLDataType {
  uint8_t code;
  uint8_t bits;
  uint16_t lanes;
};
struct DLTensor {
  void* data;
  DLDevice device;
  int32_t ndim;
  DLDataType dtype;
  int64_t* shape;
  int64_t* strides;
  uint64_t byte_offset;
};
struct DLManagedTensor {
  DLTensor dl_tensor;
  void* manager_ctx;
  void (*deleter)(DLManagedTensor* self);
};
struct DlPackContext {
  simoptica::CudaViewLease lease;
  void* consumer_stream = nullptr;
  int64_t shape[3];
  int64_t strides[3];
};

void dlpack_deleter(DLManagedTensor* self) {
  if (!self) return;
  auto* ctx = static_cast<DlPackContext*>(self->manager_ctx);
  if (ctx) {
    // Record consumer completion AFTER the consumer finishes & drops the DLPack tensor (Codex M1 #8)
    if (ctx->lease.buffer) {
      ctx->lease.buffer->record_consumer_stream_noexcept(ctx->consumer_stream);
    }
    delete ctx;
  }
  delete self;
}

void dlpack_capsule_destructor(PyObject* capsule) {
  if (PyCapsule_IsValid(capsule, "dltensor")) {
    auto* managed = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor"));
    if (managed && managed->deleter) managed->deleter(managed);
  }
}

void* resolve_dlpack_cuda_stream(const py::object& stream_obj) {
  if (stream_obj.is_none()) return nullptr;
  int64_t val = stream_obj.cast<int64_t>();
  if (val == 0) {
    throw std::invalid_argument("DLPack stream=0 is reserved and invalid for CUDA per DLPack spec.");
  }
  if (val == 1) return nullptr;  // Legacy default stream
  if (val == 2) return reinterpret_cast<void*>(static_cast<uintptr_t>(0x2));  // cudaStreamPerThread
  if (val == -1) return nullptr;  // No sync requested
  return reinterpret_cast<void*>(static_cast<uintptr_t>(val));
}

py::object make_cuda_dlpack_capsule(const simoptica::CudaViewLease& lease, void* stream, bool sync_stream) {
  if (!lease.buffer || !lease.buffer->valid()) {
    throw std::runtime_error("CudaViewHandle: underlying CUDA export buffer is invalid.");
  }
  if (sync_stream) {
    lease.sync_on_stream(stream);
  }
  // Exception-safe RAII allocation until PyCapsule_New succeeds (Codex M1 #17)
  auto ctx = std::make_unique<DlPackContext>();
  ctx->lease = lease;
  ctx->consumer_stream = stream;
  ctx->shape[0] = static_cast<int64_t>(lease.height);
  ctx->shape[1] = static_cast<int64_t>(lease.width);
  ctx->shape[2] = static_cast<int64_t>(lease.channels);
  ctx->strides[0] = static_cast<int64_t>(lease.width) * static_cast<int64_t>(lease.channels);
  ctx->strides[1] = static_cast<int64_t>(lease.channels);
  ctx->strides[2] = 1;

  auto managed = std::make_unique<DLManagedTensor>();
  managed->dl_tensor.data = lease.buffer->cuda_device_ptr();
  managed->dl_tensor.device = {kDLCUDA, lease.buffer->cuda_device_index()};
  managed->dl_tensor.ndim = 3;
  managed->dl_tensor.dtype = {1, 8, 1};
  managed->dl_tensor.shape = ctx->shape;
  managed->dl_tensor.strides = ctx->strides;
  managed->dl_tensor.byte_offset = 0;
  managed->manager_ctx = ctx.get();
  managed->deleter = &dlpack_deleter;

  PyObject* cap = PyCapsule_New(managed.get(), "dltensor", &dlpack_capsule_destructor);
  if (!cap) {
    throw py::error_already_set();
  }
  ctx.release();
  managed.release();
  return py::reinterpret_steal<py::object>(cap);
}

class CudaViewHandle {
 public:
  explicit CudaViewHandle(simoptica::CudaViewLease lease) : lease_(std::move(lease)) {}
  py::object dlpack(py::object stream) const {
    bool do_sync = true;
    if (!stream.is_none() && stream.cast<int64_t>() == -1) do_sync = false;
    return make_cuda_dlpack_capsule(lease_, resolve_dlpack_cuda_stream(stream), do_sync);
  }
  py::tuple dlpack_device() const {
    return py::make_tuple(static_cast<int>(kDLCUDA),
                          lease_.buffer ? lease_.buffer->cuda_device_index() : -1);
  }
  uint64_t device_ptr() const {
    return lease_.buffer ? reinterpret_cast<uint64_t>(lease_.buffer->cuda_device_ptr()) : 0;
  }
  int32_t cuda_device() const {
    return lease_.buffer ? lease_.buffer->cuda_device_index() : -1;
  }
  uint32_t width() const { return lease_.width; }
  uint32_t height() const { return lease_.height; }
  uint32_t channels() const { return lease_.channels; }
  uint64_t timeline_value() const { return lease_.timeline_value; }

 private:
  simoptica::CudaViewLease lease_;
};

// Convert NumPy row-major 4x4 matrix (standard Python/NumPy/SciPy convention) to column-major float[16]
std::array<float, 16> mat4_from_numpy_row_major(const py::array_t<float, py::array::c_style | py::array::forcecast>& arr) {
  if (arr.ndim() != 2 || arr.shape(0) != 4 || arr.shape(1) != 4) {
    throw std::invalid_argument("Expected 4x4 float32 matrix.");
  }
  const float* p = arr.data();
  std::array<float, 16> col{};
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      col[c * 4 + r] = p[r * 4 + c];
    }
  }
  return col;
}

// Safely decode integer index array rejecting negative values before uint32 conversion (Codex M1 #4)
std::vector<uint32_t> extract_checked_indices(const py::array& indices_raw, const char* fn_name) {
  const char kind = indices_raw.dtype().kind();
  if (kind != 'u' && kind != 'i') {
    throw std::invalid_argument(std::string(fn_name) + ": indices must have an integer dtype.");
  }
  const size_t n = static_cast<size_t>(indices_raw.size());
  std::vector<uint32_t> out(n);
  if (kind == 'i') {
    auto arr = py::array_t<int64_t, py::array::c_style | py::array::forcecast>(indices_raw);
    const int64_t* p = arr.data();
    for (size_t i = 0; i < n; ++i) {
      if (p[i] < 0 || p[i] > static_cast<int64_t>(UINT32_MAX)) {
        throw std::invalid_argument(std::string(fn_name) + ": negative or out-of-range index at " +
                                    std::to_string(i));
      }
      out[i] = static_cast<uint32_t>(p[i]);
    }
  } else {
    auto arr = py::array_t<uint64_t, py::array::c_style | py::array::forcecast>(indices_raw);
    const uint64_t* p = arr.data();
    for (size_t i = 0; i < n; ++i) {
      if (p[i] > static_cast<uint64_t>(UINT32_MAX)) {
        throw std::invalid_argument(std::string(fn_name) + ": index exceeds uint32 at " + std::to_string(i));
      }
      out[i] = static_cast<uint32_t>(p[i]);
    }
  }
  return out;
}

// Validate caller-supplied contiguous writable (H, W, 3) uint8 NumPy buffers for zero-copy write.
struct CheckedRgbOutputs {
  std::vector<py::object> keepalive;
  std::vector<py::buffer_info> infos;
  std::vector<uint8_t*> ptrs;
  std::vector<size_t> byte_sizes;
};

CheckedRgbOutputs extract_writable_rgb_buffers(const py::sequence& out_list,
                                               const std::vector<uint32_t>& widths,
                                               const std::vector<uint32_t>& heights,
                                               const char* fn_name) {
  if (static_cast<size_t>(py::len(out_list)) != widths.size()) {
    throw std::invalid_argument(std::string(fn_name) + ": out_rgb_list length (" +
                                std::to_string(py::len(out_list)) + ") must match view count (" +
                                std::to_string(widths.size()) + ").");
  }
  CheckedRgbOutputs out;
  out.keepalive.reserve(widths.size());
  out.infos.reserve(widths.size());
  out.ptrs.reserve(widths.size());
  std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
  ranges.reserve(widths.size());

  for (size_t i = 0; i < widths.size(); ++i) {
    py::object item = out_list[i];
    if (!py::isinstance<py::array>(item)) {
      throw std::invalid_argument(std::string(fn_name) + ": out_rgb_list[" + std::to_string(i) +
                                  "] must be a numpy ndarray.");
    }
    py::array arr = item.cast<py::array>();
    if (!arr.dtype().is(py::dtype::of<uint8_t>())) {
      throw std::invalid_argument(std::string(fn_name) + ": out_rgb_list[" + std::to_string(i) +
                                  "] must have dtype uint8.");
    }
    if ((arr.flags() & py::array::c_style) == 0) {
      throw std::invalid_argument(std::string(fn_name) + ": out_rgb_list[" + std::to_string(i) +
                                  "] must be C-contiguous.");
    }
    if ((arr.flags() & py::detail::npy_api::NPY_ARRAY_WRITEABLE_) == 0) {
      throw std::invalid_argument(std::string(fn_name) + ": out_rgb_list[" + std::to_string(i) +
                                  "] must be writable.");
    }
    py::buffer_info info = arr.request(/*writable=*/true);
    if (info.ndim != 3 || info.shape[0] != static_cast<py::ssize_t>(heights[i]) ||
        info.shape[1] != static_cast<py::ssize_t>(widths[i]) || info.shape[2] != 3) {
      throw std::invalid_argument(std::string(fn_name) + ": out_rgb_list[" + std::to_string(i) +
                                  "] shape must be (" + std::to_string(heights[i]) + ", " +
                                  std::to_string(widths[i]) + ", 3).");
    }
    const uintptr_t start = reinterpret_cast<uintptr_t>(info.ptr);
    const uintptr_t byte_len =
        static_cast<uintptr_t>(widths[i]) * static_cast<uintptr_t>(heights[i]) * 3u;
    const uintptr_t end = start + byte_len;
    for (size_t j = 0; j < ranges.size(); ++j) {
      if (start < ranges[j].second && ranges[j].first < end) {
        throw std::invalid_argument(std::string(fn_name) + ": out_rgb_list[" + std::to_string(i) +
                                    "] overlaps with out_rgb_list[" + std::to_string(j) + "].");
      }
    }
    ranges.emplace_back(start, end);
    out.ptrs.push_back(static_cast<uint8_t*>(info.ptr));
    out.byte_sizes.push_back(static_cast<size_t>(byte_len));
    out.infos.push_back(std::move(info));
    out.keepalive.push_back(std::move(item));
  }
  return out;
}

py::list aovs_to_py_list(const std::vector<std::unordered_map<std::string, simoptica::AovBuffer>>& aovs) {
  py::list aov_list;
  for (const auto& m : aovs) {
    py::dict aov_dict;
    for (const auto& [name, ab] : m) {
      if (ab.channels == 1) {
        py::array_t<float> a({static_cast<py::ssize_t>(ab.height), static_cast<py::ssize_t>(ab.width)});
        std::memcpy(a.mutable_data(), ab.data.data(), ab.data.size() * sizeof(float));
        aov_dict[py::str(name)] = std::move(a);
      } else {
        py::array_t<float> a({static_cast<py::ssize_t>(ab.height),
                              static_cast<py::ssize_t>(ab.width),
                              static_cast<py::ssize_t>(ab.channels)});
        std::memcpy(a.mutable_data(), ab.data.data(), ab.data.size() * sizeof(float));
        aov_dict[py::str(name)] = std::move(a);
      }
    }
    aov_list.append(std::move(aov_dict));
  }
  return aov_list;
}

}  // namespace

PYBIND11_MODULE(simoptica, m) {
  m.doc() = "SimOptica: clean-room Vulkan PBR path tracer";
  m.attr("__version__") = SIMOPTICA_VERSION_STRING;
  m.attr("BUILD_ENABLE_DLSS") = (SIMOPTICA_ENABLE_DLSS != 0);
  m.attr("BUILD_ENABLE_CUDA_INTEROP") = (SIMOPTICA_ENABLE_CUDA_INTEROP != 0);

  py::enum_<simoptica::DenoiserMode>(m, "DenoiserMode")
      .value("OFF", simoptica::DenoiserMode::Off)
      .value("DLSS_RR", simoptica::DenoiserMode::DlssRayReconstruction)
      .export_values();

  py::enum_<simoptica::MissingNormalMode>(m, "MissingNormalMode")
      .value("CREASE_SMOOTH", simoptica::MissingNormalMode::CreaseSmooth)
      .value("FLAT", simoptica::MissingNormalMode::Flat)
      .value("SMOOTH", simoptica::MissingNormalMode::Smooth)
      .export_values();

  py::enum_<simoptica::AlphaMode>(m, "AlphaMode")
      .value("OPAQUE", simoptica::AlphaMode::Opaque)
      .value("MASK", simoptica::AlphaMode::Mask)
      .value("BLEND", simoptica::AlphaMode::Blend)
      .export_values();

  py::enum_<simoptica::LightType>(m, "LightType")
      .value("DIRECTIONAL", simoptica::LightType::Directional)
      .value("POINT", simoptica::LightType::Point)
      .value("SPOT", simoptica::LightType::Spot)
      .export_values();

  py::enum_<simoptica::TonemapMethod>(m, "TonemapMethod")
      .value("LINEAR", simoptica::TonemapMethod::Linear)
      .value("ACES", simoptica::TonemapMethod::Aces)
      .value("CLIP", simoptica::TonemapMethod::Clip)
      .value("KHRONOS_PBR_NEUTRAL", simoptica::TonemapMethod::KhronosPbrNeutral)
      .value("AGX", simoptica::TonemapMethod::AgX)
      .export_values();

  py::class_<simoptica::TextureTransform>(m, "TextureTransform")
      .def(py::init<>())
      .def_readwrite("offset", &simoptica::TextureTransform::offset)
      .def_readwrite("scale", &simoptica::TextureTransform::scale)
      .def_readwrite("rotation", &simoptica::TextureTransform::rotation);

  py::class_<simoptica::MaterialSpec>(m, "MaterialSpec")
      .def(py::init<>())
      .def_readwrite("base_color", &simoptica::MaterialSpec::base_color)
      .def_readwrite("emissive", &simoptica::MaterialSpec::emissive)
      .def_readwrite("metallic", &simoptica::MaterialSpec::metallic)
      .def_readwrite("roughness", &simoptica::MaterialSpec::roughness)
      .def_readwrite("ior", &simoptica::MaterialSpec::ior)
      .def_readwrite("transmission", &simoptica::MaterialSpec::transmission)
      .def_readwrite("specular_color", &simoptica::MaterialSpec::specular_color)
      .def_readwrite("specular_factor", &simoptica::MaterialSpec::specular_factor)
      .def_readwrite("attenuation_color", &simoptica::MaterialSpec::attenuation_color)
      .def_readwrite("attenuation_distance", &simoptica::MaterialSpec::attenuation_distance)
      .def_readwrite("clearcoat_factor", &simoptica::MaterialSpec::clearcoat_factor)
      .def_readwrite("clearcoat_roughness", &simoptica::MaterialSpec::clearcoat_roughness)
      .def_readwrite("normal_scale", &simoptica::MaterialSpec::normal_scale)
      .def_readwrite("occlusion_strength", &simoptica::MaterialSpec::occlusion_strength)
      .def_readwrite("alpha_mode", &simoptica::MaterialSpec::alpha_mode)
      .def_readwrite("alpha_cutoff", &simoptica::MaterialSpec::alpha_cutoff)
      .def_readwrite("double_sided", &simoptica::MaterialSpec::double_sided)
      .def_readwrite("max_surface_index", &simoptica::MaterialSpec::max_surface_index)
      .def_property(
          "base_color_texture",
          [](const simoptica::MaterialSpec& s) { return s.base_color_texture.value; },
          [](simoptica::MaterialSpec& s, uint64_t v) { s.base_color_texture = simoptica::TextureId(v); })
      .def_property(
          "normal_texture",
          [](const simoptica::MaterialSpec& s) { return s.normal_texture.value; },
          [](simoptica::MaterialSpec& s, uint64_t v) { s.normal_texture = simoptica::TextureId(v); })
      .def_property(
          "metallic_roughness_texture",
          [](const simoptica::MaterialSpec& s) { return s.metallic_roughness_texture.value; },
          [](simoptica::MaterialSpec& s, uint64_t v) { s.metallic_roughness_texture = simoptica::TextureId(v); })
      .def_property(
          "emissive_texture",
          [](const simoptica::MaterialSpec& s) { return s.emissive_texture.value; },
          [](simoptica::MaterialSpec& s, uint64_t v) { s.emissive_texture = simoptica::TextureId(v); })
      .def_property(
          "occlusion_texture",
          [](const simoptica::MaterialSpec& s) { return s.occlusion_texture.value; },
          [](simoptica::MaterialSpec& s, uint64_t v) { s.occlusion_texture = simoptica::TextureId(v); })
      .def_property(
          "transmission_texture",
          [](const simoptica::MaterialSpec& s) { return s.transmission_texture.value; },
          [](simoptica::MaterialSpec& s, uint64_t v) { s.transmission_texture = simoptica::TextureId(v); })
      .def_property(
          "clearcoat_texture",
          [](const simoptica::MaterialSpec& s) { return s.clearcoat_texture.value; },
          [](simoptica::MaterialSpec& s, uint64_t v) { s.clearcoat_texture = simoptica::TextureId(v); })
      .def_property(
          "clearcoat_roughness_texture",
          [](const simoptica::MaterialSpec& s) { return s.clearcoat_roughness_texture.value; },
          [](simoptica::MaterialSpec& s, uint64_t v) { s.clearcoat_roughness_texture = simoptica::TextureId(v); })
      .def_readwrite("uv_transform", &simoptica::MaterialSpec::uv_transform);

  py::class_<simoptica::LightSpec>(m, "LightSpec")
      .def(py::init<>())
      .def_readwrite("type", &simoptica::LightSpec::type)
      .def_readwrite("position", &simoptica::LightSpec::position)
      .def_readwrite("direction", &simoptica::LightSpec::direction)
      .def_readwrite("rotation_deg", &simoptica::LightSpec::rotation_deg)
      .def_readwrite("use_euler", &simoptica::LightSpec::use_euler)
      .def_readwrite("color", &simoptica::LightSpec::color)
      .def_readwrite("intensity", &simoptica::LightSpec::intensity)
      .def_readwrite("radius", &simoptica::LightSpec::radius)
      .def_readwrite("range", &simoptica::LightSpec::range)
      .def_readwrite("attenuation_mode", &simoptica::LightSpec::attenuation_mode)
      .def_readwrite("inner_cone_deg", &simoptica::LightSpec::inner_cone_deg)
      .def_readwrite("outer_cone_deg", &simoptica::LightSpec::outer_cone_deg)
      .def_readwrite("enabled", &simoptica::LightSpec::enabled);

  py::class_<simoptica::EnvironmentSpec>(m, "EnvironmentSpec")
      .def(py::init<>())
      .def_readwrite("ambient_color", &simoptica::EnvironmentSpec::ambient_color)
      .def_readwrite("ambient_intensity", &simoptica::EnvironmentSpec::ambient_intensity)
      .def_readwrite("sky_zenith", &simoptica::EnvironmentSpec::sky_zenith)
      .def_readwrite("sky_horizon", &simoptica::EnvironmentSpec::sky_horizon)
      .def_readwrite("sky_ground", &simoptica::EnvironmentSpec::sky_ground)
      .def_readwrite("enabled", &simoptica::EnvironmentSpec::enabled);

  py::class_<simoptica::TonemapSpec>(m, "TonemapSpec")
      .def(py::init<>())
      .def_readwrite("method", &simoptica::TonemapSpec::method)
      .def_readwrite("exposure", &simoptica::TonemapSpec::exposure)
      .def_readwrite("exposure_is_ev", &simoptica::TonemapSpec::exposure_is_ev)
      .def_readwrite("temperature", &simoptica::TonemapSpec::temperature)
      .def_readwrite("tint", &simoptica::TonemapSpec::tint)
      .def_readwrite("brightness", &simoptica::TonemapSpec::brightness)
      .def_readwrite("contrast", &simoptica::TonemapSpec::contrast)
      .def_readwrite("saturation", &simoptica::TonemapSpec::saturation)
      .def_readwrite("vignette", &simoptica::TonemapSpec::vignette)
      .def_readwrite("active", &simoptica::TonemapSpec::active);

  py::class_<simoptica::RendererConfig>(
      m, "RendererConfig",
      "Configuration for constructing a simoptica.Renderer session.\n\n"
      "Fields:\n"
      "  cuda_device (int): CUDA device index (-1 = auto-select first discrete RT GPU).\n"
      "  width, height (int): Default viewport dimensions.\n"
      "  denoiser (DenoiserMode): Session-wide denoiser gate (OFF disables denoising\n"
      "    for all calls; DLSS_RR allows per-call RenderBudget.denoiser selection).\n"
      "  require_dlss (bool): Fail explicitly if DLSS-RR is unavailable.\n"
      "  enable_validation (bool): Enable Vulkan Validation + SyncVal (must be set on\n"
      "    first Renderer in process or via SIMOPTICA_VALIDATION=1).\n"
      "  enable_cuda_interop (bool): Enable Vulkan-CUDA external memory/semaphore export.\n"
      "  missing_normal_mode (MissingNormalMode): Normal synthesis for glTF meshes without NORMAL.\n"
      "  missing_normal_crease_deg (float): Crease angle in degrees for CREASE_SMOOTH (default 40.0).\n"
      "  shader_dir, pipeline_cache_dir, ngx_data_dir (str): Optional runtime override paths.")
      .def(py::init<>())
      .def_readwrite("cuda_device", &simoptica::RendererConfig::cuda_device)
      .def_readwrite("width", &simoptica::RendererConfig::width)
      .def_readwrite("height", &simoptica::RendererConfig::height)
      .def_readwrite("denoiser", &simoptica::RendererConfig::denoiser)
      .def_readwrite("require_dlss", &simoptica::RendererConfig::require_dlss)
      .def_readwrite("enable_validation", &simoptica::RendererConfig::enable_validation)
      .def_readwrite("enable_cuda_interop", &simoptica::RendererConfig::enable_cuda_interop)
      .def_readwrite("missing_normal_mode", &simoptica::RendererConfig::missing_normal_mode)
      .def_readwrite("missing_normal_crease_deg", &simoptica::RendererConfig::missing_normal_crease_deg)
      .def_readwrite("shader_dir", &simoptica::RendererConfig::shader_dir)
      .def_readwrite("pipeline_cache_dir", &simoptica::RendererConfig::pipeline_cache_dir)
      .def_readwrite("ngx_data_dir", &simoptica::RendererConfig::ngx_data_dir);

  py::class_<simoptica::CameraSpec>(
      m, "CameraSpec",
      "Per-view pinhole camera specification with optional OpenCV skew and 256x3 sRGB response LUT.\n\n"
      "World space is right-handed Y-up; camera pose is world_from_camera (4x4 row-major via\n"
      "set_pose_row_major, with camera looking along -Z and +Y up). Temporal history is keyed\n"
      "by camera_id and automatically reset on resolution/intrinsic changes or reset_history=True.")
      .def(py::init<>())
      .def_readwrite("camera_id", &simoptica::CameraSpec::camera_id)
      .def_readwrite("width", &simoptica::CameraSpec::width)
      .def_readwrite("height", &simoptica::CameraSpec::height)
      .def_readwrite("fx", &simoptica::CameraSpec::fx)
      .def_readwrite("fy", &simoptica::CameraSpec::fy)
      .def_readwrite("cx", &simoptica::CameraSpec::cx)
      .def_readwrite("cy", &simoptica::CameraSpec::cy)
      .def_readwrite("skew", &simoptica::CameraSpec::skew)
      .def_readwrite("near_plane", &simoptica::CameraSpec::near_plane)
      .def_readwrite("far_plane", &simoptica::CameraSpec::far_plane)
      .def_readwrite("world_from_camera", &simoptica::CameraSpec::world_from_camera)
      .def("set_pose_row_major",
           [](simoptica::CameraSpec& c, py::array_t<float, py::array::c_style | py::array::forcecast> mat) {
             c.world_from_camera = mat4_from_numpy_row_major(mat);
           })
      .def("set_response_lut",
           [](simoptica::CameraSpec& c, py::array_t<uint8_t, py::array::c_style | py::array::forcecast> lut) {
             if (lut.size() != 256 * 3) {
               throw std::invalid_argument("response_lut must contain exactly 256*3=768 uint8 entries.");
             }
             c.response_lut.assign(lut.data(), lut.data() + lut.size());
           })
      .def("clear_response_lut", [](simoptica::CameraSpec& c) { c.response_lut.clear(); })
      .def_readwrite("reset_history", &simoptica::CameraSpec::reset_history);

  py::class_<simoptica::RenderBudget>(
      m, "RenderBudget",
      "Per-call path-tracing quality and denoiser budget.\n\n"
      "Fields:\n"
      "  direct_samples (int): Direct lighting rounds per pixel (default 1).\n"
      "  indirect_samples (int): Indirect GI rays per pixel (default 4).\n"
      "  max_surface_index (int): Max path depth for transmission/specular (clamped to 1..64).\n"
      "  max_diffuse_bounces (int): Opaque diffuse bounce cap (default 2; 0 = follow max_surface_index).\n"
      "  denoiser (DenoiserMode): Per-call denoiser mode (gated by RendererConfig.denoiser).\n"
      "  seed_salt (int): Deterministic RNG seed salt.\n"
      "  enable_jitter (bool): Sub-pixel Halton jitter when DLSS-RR is active.\n"
      "  use_rt_pipeline_indirect (bool): Use VK_KHR_ray_tracing_pipeline instead of Compute RayQuery.")
      .def(py::init<>())
      .def_readwrite("direct_samples", &simoptica::RenderBudget::direct_samples)
      .def_readwrite("indirect_samples", &simoptica::RenderBudget::indirect_samples)
      .def_readwrite("max_surface_index", &simoptica::RenderBudget::max_surface_index)
      .def_readwrite("max_diffuse_bounces", &simoptica::RenderBudget::max_diffuse_bounces)
      .def_readwrite("denoiser", &simoptica::RenderBudget::denoiser)
      .def_readwrite("seed_salt", &simoptica::RenderBudget::seed_salt)
      .def_readwrite("enable_jitter", &simoptica::RenderBudget::enable_jitter)
      .def_readwrite("use_rt_pipeline_indirect", &simoptica::RenderBudget::use_rt_pipeline_indirect);

  py::class_<simoptica::RenderTicket>(m, "RenderTicket")
      .def_readonly("renderer_id", &simoptica::RenderTicket::renderer_id)
      .def_readonly("ticket_id", &simoptica::RenderTicket::ticket_id)
      .def_readonly("timeline_value", &simoptica::RenderTicket::timeline_value)
      .def_readonly("view_count", &simoptica::RenderTicket::view_count)
      .def_readonly("widths", &simoptica::RenderTicket::widths)
      .def_readonly("heights", &simoptica::RenderTicket::heights)
      .def_readonly("aovs", &simoptica::RenderTicket::aovs)
      .def_readonly("active", &simoptica::RenderTicket::active);

  py::class_<simoptica::SubmitTimingBreakdown>(m, "SubmitTimingBreakdown")
      .def_readonly("prepare_ms", &simoptica::SubmitTimingBreakdown::prepare_ms)
      .def_readonly("record_pre_ngx_ms", &simoptica::SubmitTimingBreakdown::record_pre_ngx_ms)
      .def_readonly("ngx_evaluate_cpu_ms", &simoptica::SubmitTimingBreakdown::ngx_evaluate_cpu_ms)
      .def_readonly("record_post_ngx_ms", &simoptica::SubmitTimingBreakdown::record_post_ngx_ms)
      .def_readonly("queue_submit_ms", &simoptica::SubmitTimingBreakdown::queue_submit_ms)
      .def_readonly("gpu_wait_ms", &simoptica::SubmitTimingBreakdown::gpu_wait_ms)
      .def_readonly("readback_copy_ms", &simoptica::SubmitTimingBreakdown::readback_copy_ms)
      .def_readonly("total_ms", &simoptica::SubmitTimingBreakdown::total_ms)
      .def_readonly("view_count", &simoptica::SubmitTimingBreakdown::view_count)
      .def_readonly("dlss_executed", &simoptica::SubmitTimingBreakdown::dlss_executed);

  py::class_<simoptica::RendererStats>(m, "RendererStats")
      .def_readonly("output_frames", &simoptica::RendererStats::output_frames)
      .def_readonly("path_samples", &simoptica::RendererStats::path_samples)
      .def_readonly("dlss_evaluations", &simoptica::RendererStats::dlss_evaluations)
      .def_readonly("history_commits", &simoptica::RendererStats::history_commits)
      .def_readonly("dynamic_blas_refits", &simoptica::RendererStats::dynamic_blas_refits)
      .def_readonly("dynamic_blas_builds", &simoptica::RendererStats::dynamic_blas_builds);

  py::class_<simoptica::DeviceInfo>(m, "DeviceInfo")
      .def_readonly("device_name", &simoptica::DeviceInfo::device_name)
      .def_readonly("driver_version", &simoptica::DeviceInfo::driver_version)
      .def_readonly("gpu_uuid_hex", &simoptica::DeviceInfo::gpu_uuid_hex)
      .def_readonly("api_version", &simoptica::DeviceInfo::api_version)
      .def_readonly("has_ray_query", &simoptica::DeviceInfo::has_ray_query)
      .def_readonly("has_ray_tracing_pipeline", &simoptica::DeviceInfo::has_ray_tracing_pipeline)
      .def_readonly("has_cuda_interop", &simoptica::DeviceInfo::has_cuda_interop)
      .def_readonly("has_dlss_rr", &simoptica::DeviceInfo::has_dlss_rr)
      .def_readonly("dlss_status", &simoptica::DeviceInfo::dlss_status)
      .def_readonly("validation_enabled", &simoptica::DeviceInfo::validation_enabled)
      .def_readonly("sync_validation_enabled", &simoptica::DeviceInfo::sync_validation_enabled)
      .def_readonly("validation_error_count", &simoptica::DeviceInfo::validation_error_count);

  py::class_<CudaViewHandle>(
      m, "CudaViewHandle",
      "CUDA DLPack export handle for a rendered RGB8 view (H, W, 3) uint8.\n\n"
      "Implements __dlpack__(stream=...) and __dlpack_device__(). Synchronizes on the\n"
      "Vulkan-CUDA timeline semaphore before consumer access and records consumer stream\n"
      "completion when the exported DLPack capsule is released.")
      .def("__dlpack__", &CudaViewHandle::dlpack, py::arg("stream") = py::none())
      .def("__dlpack_device__", &CudaViewHandle::dlpack_device)
      .def_property_readonly("device_ptr", &CudaViewHandle::device_ptr)
      .def_property_readonly("cuda_device", &CudaViewHandle::cuda_device)
      .def_property_readonly("width", &CudaViewHandle::width)
      .def_property_readonly("height", &CudaViewHandle::height)
      .def_property_readonly("channels", &CudaViewHandle::channels)
      .def_property_readonly("timeline_value", &CudaViewHandle::timeline_value);

  py::class_<simoptica::Renderer>(
      m, "Renderer",
      "Headless multi-view Vulkan 1.4 PBR path tracer session.\n\n"
      "Shares a process-wide BackendRuntime (Vulkan device, Slang compiler, NGX context)\n"
      "while owning isolated scene assets, per-camera temporal history slots, and at most\n"
      "one in-flight async RenderTicket. Call close() when finished to release GPU resources.")
      .def(py::init<const simoptica::RendererConfig&>(), py::arg("config") = simoptica::RendererConfig{})
      .def("close", &simoptica::Renderer::close, "Release all session GPU resources and camera slots.")
      .def_property_readonly("is_closed", &simoptica::Renderer::is_closed)
      .def("device_info", &simoptica::Renderer::device_info, "Return Vulkan/DLSS/CUDA device capabilities and validation counts.")
      .def("stats", &simoptica::Renderer::stats, "Return cumulative frame, sample, DLSS, and BLAS counters.")
      .def("reset_stats", &simoptica::Renderer::reset_stats, "Zero cumulative renderer counters without resetting temporal history.")
      .def("reset_history", &simoptica::Renderer::reset_history, py::arg("camera_id") = "",
           "Reset temporal/DLSS history for camera_id, or all cameras when camera_id is empty.")
      .def("camera_history_frames", &simoptica::Renderer::camera_history_frames, py::arg("camera_id"),
           "Return committed temporal history frame count for camera_id.")
      .def("wait_idle", &simoptica::Renderer::wait_idle, "Wait until all submitted GPU work completes.")

      // Textures
      .def(
          "create_texture",
          [](simoptica::Renderer& self,
             py::array_t<uint8_t, py::array::c_style | py::array::forcecast> pixels,
             bool srgb) {
            if (pixels.ndim() != 3 || (pixels.shape(2) != 1 && pixels.shape(2) != 3 && pixels.shape(2) != 4)) {
              throw std::invalid_argument("create_texture expects (H, W, C) uint8 with C in {1, 3, 4}.");
            }
            return self.create_texture(
                pixels.data(), static_cast<uint32_t>(pixels.shape(1)),
                static_cast<uint32_t>(pixels.shape(0)), static_cast<uint32_t>(pixels.shape(2)), srgb).value;
          },
          py::arg("pixels"), py::arg("srgb") = true)
      .def(
          "update_texture",
          [](simoptica::Renderer& self,
             uint64_t tex_id,
             py::array_t<uint8_t, py::array::c_style | py::array::forcecast> pixels) {
            if (pixels.ndim() != 3) {
              throw std::invalid_argument("update_texture expects (H, W, C) uint8.");
            }
            self.update_texture(
                simoptica::TextureId(tex_id), pixels.data(), static_cast<uint32_t>(pixels.shape(1)),
                static_cast<uint32_t>(pixels.shape(0)), static_cast<uint32_t>(pixels.shape(2)));
          },
          py::arg("tex_id"), py::arg("pixels"))
      .def("destroy_texture", [](simoptica::Renderer& self, uint64_t id) { self.destroy_texture(simoptica::TextureId(id)); })

      // Materials
      .def("create_material",
           [](simoptica::Renderer& self, const simoptica::MaterialSpec& spec) { return self.create_material(spec).value; })
      .def("update_material",
           [](simoptica::Renderer& self, uint64_t id, const simoptica::MaterialSpec& spec) {
             self.update_material(simoptica::MaterialId(id), spec);
           })
      .def("destroy_material", [](simoptica::Renderer& self, uint64_t id) { self.destroy_material(simoptica::MaterialId(id)); })

      // Meshes & GLB
      .def("load_glb",
           [](simoptica::Renderer& self, const std::string& path) {
             auto ids = self.load_glb(path);
             std::vector<uint64_t> raw;
             raw.reserve(ids.size());
             for (auto id : ids) raw.push_back(id.value);
             return raw;
           },
           py::arg("path"))
      .def(
          "add_mesh",
          [](simoptica::Renderer& self,
             py::array_t<float, py::array::c_style | py::array::forcecast> positions,
             py::array indices_raw,
             py::object normals_obj,
             py::object uvs_obj,
             uint64_t material_id,
             bool dynamic) {
            if (positions.ndim() != 2 || positions.shape(1) != 3) {
              throw std::invalid_argument("add_mesh: positions must be (V, 3) float32.");
            }
            std::vector<uint32_t> idx = extract_checked_indices(indices_raw, "add_mesh");
            const size_t nv = static_cast<size_t>(positions.shape(0));
            const float* pp = positions.data();

            const float* np_ptr = nullptr;
            py::array_t<float, py::array::c_style | py::array::forcecast> normals_arr;
            if (!normals_obj.is_none()) {
              normals_arr = normals_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
              if (normals_arr.ndim() != 2 || normals_arr.shape(0) != static_cast<py::ssize_t>(nv) || normals_arr.shape(1) != 3) {
                throw std::invalid_argument("add_mesh: normals must be (V, 3) float32.");
              }
              np_ptr = normals_arr.data();
            }

            const float* uv_ptr = nullptr;
            py::array_t<float, py::array::c_style | py::array::forcecast> uvs_arr;
            if (!uvs_obj.is_none()) {
              uvs_arr = uvs_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
              if (uvs_arr.ndim() != 2 || uvs_arr.shape(0) != static_cast<py::ssize_t>(nv) || uvs_arr.shape(1) != 2) {
                throw std::invalid_argument("add_mesh: uvs must be (V, 2) float32.");
              }
              uv_ptr = uvs_arr.data();
            }

            std::vector<simoptica::GpuVertex> verts(nv);
            for (size_t i = 0; i < nv; ++i) {
              verts[i].px = pp[i * 3 + 0];
              verts[i].py = pp[i * 3 + 1];
              verts[i].pz = pp[i * 3 + 2];
              verts[i].nx = np_ptr ? np_ptr[i * 3 + 0] : 0.0f;
              verts[i].ny = np_ptr ? np_ptr[i * 3 + 1] : 1.0f;
              verts[i].nz = np_ptr ? np_ptr[i * 3 + 2] : 0.0f;
              verts[i].u = uv_ptr ? uv_ptr[i * 2 + 0] : 0.0f;
              verts[i].v = uv_ptr ? uv_ptr[i * 2 + 1] : 0.0f;
            }
            if (!np_ptr && idx.size() >= 3) {
              std::vector<std::array<float, 3>> acc(nv, {0.0f, 0.0f, 0.0f});
              for (size_t t = 0; t + 2 < idx.size(); t += 3) {
                uint32_t i0 = idx[t], i1 = idx[t + 1], i2 = idx[t + 2];
                if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
                float ax = verts[i1].px - verts[i0].px, ay = verts[i1].py - verts[i0].py, az = verts[i1].pz - verts[i0].pz;
                float bx = verts[i2].px - verts[i0].px, by = verts[i2].py - verts[i0].py, bz = verts[i2].pz - verts[i0].pz;
                float nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
                for (uint32_t k : {i0, i1, i2}) { acc[k][0] += nx; acc[k][1] += ny; acc[k][2] += nz; }
              }
              for (size_t i = 0; i < nv; ++i) {
                float l = std::sqrt(acc[i][0] * acc[i][0] + acc[i][1] * acc[i][1] + acc[i][2] * acc[i][2]);
                if (l > 1e-8f) { verts[i].nx = acc[i][0] / l; verts[i].ny = acc[i][1] / l; verts[i].nz = acc[i][2] / l; }
              }
            }
            return self.add_mesh(verts, idx, simoptica::MaterialId(material_id), dynamic).value;
          },
          py::arg("positions"), py::arg("indices"), py::arg("normals") = py::none(),
          py::arg("uvs") = py::none(), py::arg("material_id"), py::arg("dynamic") = false)
      .def(
          "update_mesh_vertices",
          [](simoptica::Renderer& self,
             uint64_t mesh_id,
             py::array_t<float, py::array::c_style | py::array::forcecast> positions,
             py::object normals_obj) {
            if (positions.ndim() != 2 || positions.shape(1) != 3) {
              throw std::invalid_argument("update_mesh_vertices: positions must be (V, 3) float32.");
            }
            const py::ssize_t nv = positions.shape(0);
            const float* np_ptr = nullptr;
            py::array_t<float, py::array::c_style | py::array::forcecast> normals_arr;
            if (!normals_obj.is_none()) {
              normals_arr = normals_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
              if (normals_arr.ndim() != 2 || normals_arr.shape(0) != nv || normals_arr.shape(1) != 3) {
                throw std::invalid_argument("update_mesh_vertices: normals must be (V, 3) float32.");
              }
              np_ptr = normals_arr.data();
            }
            self.update_mesh_vertices(simoptica::MeshId(mesh_id), positions.data(), np_ptr,
                                      static_cast<uint32_t>(nv));
          },
          py::arg("mesh_id"), py::arg("positions"), py::arg("normals") = py::none())
      .def(
          "update_mesh_geometry",
          [](simoptica::Renderer& self,
             uint64_t mesh_id,
             py::array_t<float, py::array::c_style | py::array::forcecast> positions,
             py::array indices_raw,
             py::object normals_obj,
             int64_t active_triangle_count,
             bool topology_changed) {
            if (positions.ndim() != 2 || positions.shape(1) != 3) {
              throw std::invalid_argument("update_mesh_geometry: positions must be (V, 3) float32.");
            }
            std::vector<uint32_t> idx = extract_checked_indices(indices_raw, "update_mesh_geometry");
            const py::ssize_t nv = positions.shape(0);
            uint32_t tri_cnt = active_triangle_count >= 0
                                   ? static_cast<uint32_t>(active_triangle_count)
                                   : static_cast<uint32_t>(idx.size() / 3u);
            if (static_cast<size_t>(tri_cnt) * 3u > idx.size()) {
              throw std::invalid_argument("update_mesh_geometry: active_triangle_count exceeds indices length.");
            }
            const float* np_ptr = nullptr;
            py::array_t<float, py::array::c_style | py::array::forcecast> normals_arr;
            if (!normals_obj.is_none()) {
              normals_arr = normals_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
              if (normals_arr.ndim() != 2 || normals_arr.shape(0) != nv || normals_arr.shape(1) != 3) {
                throw std::invalid_argument("update_mesh_geometry: normals must be (V, 3) float32.");
              }
              np_ptr = normals_arr.data();
            }
            self.update_mesh_geometry(simoptica::MeshId(mesh_id), positions.data(),
                                      static_cast<uint32_t>(nv), idx.data(),
                                      tri_cnt, np_ptr, topology_changed);
          },
          py::arg("mesh_id"), py::arg("positions"), py::arg("indices"),
          py::arg("normals") = py::none(), py::arg("active_triangle_count") = -1,
          py::arg("topology_changed") = true)
      .def("remove_mesh", [](simoptica::Renderer& self, uint64_t id) { self.remove_mesh(simoptica::MeshId(id)); })

      // Instances
      .def(
          "add_instance",
          [](simoptica::Renderer& self,
             uint64_t mesh_id,
             py::array_t<float, py::array::c_style | py::array::forcecast> matrix,
             bool visible) {
            return self.add_instance(simoptica::MeshId(mesh_id), mat4_from_numpy_row_major(matrix), visible).value;
          },
          py::arg("mesh_id"), py::arg("matrix"), py::arg("visible") = true)
      .def(
          "set_instance_transforms",
          [](simoptica::Renderer& self,
             py::array_t<uint64_t, py::array::c_style | py::array::forcecast> handles,
             py::array_t<float, py::array::c_style | py::array::forcecast> matrices) {
            if (handles.ndim() != 1 || matrices.ndim() != 3 ||
                matrices.shape(0) != handles.shape(0) || matrices.shape(1) != 4 || matrices.shape(2) != 4) {
              throw std::invalid_argument("set_instance_transforms expects handles(N,) uint64 and matrices(N,4,4) float32.");
            }
            const size_t N = static_cast<size_t>(handles.shape(0));
            std::vector<simoptica::InstanceId> hvec(N);
            std::vector<std::array<float, 16>> mvec(N);
            const uint64_t* hp = handles.data();
            const float* mp = matrices.data();
            for (size_t i = 0; i < N; ++i) {
              hvec[i] = simoptica::InstanceId(hp[i]);
              const float* m = mp + i * 16;
              for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) mvec[i][c * 4 + r] = m[r * 4 + c];
            }
            self.set_instance_transforms(hvec, mvec);
          },
          py::arg("handles"), py::arg("matrices"))
      .def("set_instance_visible",
           [](simoptica::Renderer& self, uint64_t id, bool visible) {
             self.set_instance_visible(simoptica::InstanceId(id), visible);
           })
      .def("remove_instance", [](simoptica::Renderer& self, uint64_t id) { self.remove_instance(simoptica::InstanceId(id)); })

      // Lights / Environment / Tonemap / Clear
      .def("set_lights", &simoptica::Renderer::set_lights)
      .def("set_environment", &simoptica::Renderer::set_environment)
      .def("set_tonemap", &simoptica::Renderer::set_tonemap)
      .def("clear_scene", &simoptica::Renderer::clear_scene)

      // Full PBR render_views
      .def(
          "render_views",
          [](simoptica::Renderer& self,
             std::vector<simoptica::CameraSpec> views,
             simoptica::RenderBudget budget,
             std::vector<std::string> aovs) {
            simoptica::RenderBatchResult res;
            {
              py::gil_scoped_release release;
              res = self.render_views(views, budget, aovs);
            }
            py::list rgb_list;
            for (size_t i = 0; i < res.rgb_images.size(); ++i) {
              const uint32_t W = res.widths[i];
              const uint32_t H = res.heights[i];
              py::array_t<uint8_t> arr({static_cast<py::ssize_t>(H),
                                        static_cast<py::ssize_t>(W),
                                        static_cast<py::ssize_t>(3)});
              std::memcpy(arr.mutable_data(), res.rgb_images[i].data(), res.rgb_images[i].size());
              rgb_list.append(std::move(arr));
            }
            py::dict out;
            out["rgb"] = std::move(rgb_list);
            out["aovs"] = aovs_to_py_list(res.aovs);
            out["timing"] = res.timing;
            out["timeline_value"] = res.timeline_value;
            return out;
          },
          py::arg("views"), py::arg("budget") = simoptica::RenderBudget{},
          py::arg("aovs") = std::vector<std::string>{},
          "Render one or more CameraSpec views synchronously and return dict(rgb, aovs, timing, timeline_value).")

      // Direct write into caller-supplied contiguous (H, W, 3) uint8 arrays (avoids intermediate host RGB allocation)
      .def(
          "render_views_into",
          [](simoptica::Renderer& self,
             std::vector<simoptica::CameraSpec> views,
             simoptica::RenderBudget budget,
             py::sequence out_rgb_list,
             std::vector<std::string> aovs) {
            std::vector<uint32_t> widths;
            std::vector<uint32_t> heights;
            widths.reserve(views.size());
            heights.reserve(views.size());
            for (const auto& v : views) {
              widths.push_back(v.width);
              heights.push_back(v.height);
            }
            auto checked = extract_writable_rgb_buffers(out_rgb_list, widths, heights, "render_views_into");
            simoptica::CollectBatchResult res;
            {
              py::gil_scoped_release release;
              res = self.render_views_into(views, checked.ptrs, checked.byte_sizes, budget, aovs);
            }
            py::dict out;
            out["aovs"] = aovs_to_py_list(res.aovs);
            out["timing"] = res.timing;
            out["timeline_value"] = res.timeline_value;
            return out;
          },
          py::arg("views"), py::arg("budget"), py::arg("out_rgb_list"),
          py::arg("aovs") = std::vector<std::string>{},
          "Render views synchronously and copy RGB8 directly into caller-owned contiguous (H, W, 3) uint8 buffers.")

      // Async ticket API: submit_views / collect_into / cancel_pending
      .def(
          "submit_views",
          [](simoptica::Renderer& self,
             std::vector<simoptica::CameraSpec> views,
             simoptica::RenderBudget budget,
             std::vector<std::string> aovs) {
            py::gil_scoped_release release;
            return self.submit_views(views, budget, aovs);
          },
          py::arg("views"), py::arg("budget") = simoptica::RenderBudget{},
          py::arg("aovs") = std::vector<std::string>{},
          "Submit a multi-view render asynchronously (at most one pending RenderTicket per Renderer).")
      .def(
          "collect_into",
          [](simoptica::Renderer& self,
             simoptica::RenderTicket& ticket,
             py::sequence out_rgb_list,
             py::object timeout_ms_obj) {
            int64_t timeout_ms = -1;
            if (!timeout_ms_obj.is_none()) {
              timeout_ms = timeout_ms_obj.cast<int64_t>();
              if (timeout_ms < 0) {
                throw std::invalid_argument("collect_into: timeout_ms must be >= 0 or None.");
              }
            }
            if (ticket.renderer_id != self.renderer_id()) {
              throw std::invalid_argument(
                  "collect_into: RenderTicket does not belong to this Renderer instance.");
            }
            auto checked = extract_writable_rgb_buffers(
                out_rgb_list, ticket.widths, ticket.heights, "collect_into");
            simoptica::CollectBatchResult res;
            {
              py::gil_scoped_release release;
              res = self.collect_into(ticket, checked.ptrs, checked.byte_sizes, timeout_ms);
            }
            if (!res.completed) {
              PyErr_SetString(PyExc_TimeoutError, "collect_into timed out waiting for GPU timeline.");
              throw py::error_already_set();
            }
            py::dict out;
            out["aovs"] = aovs_to_py_list(res.aovs);
            out["timing"] = res.timing;
            out["timeline_value"] = res.timeline_value;
            return out;
          },
          py::arg("ticket"), py::arg("out_rgb_list"), py::arg("timeout_ms") = py::none())
      .def("cancel_pending",
           [](simoptica::Renderer& self) {
             py::gil_scoped_release release;
             self.cancel_pending();
           })
      .def_property_readonly("has_pending_ticket", &simoptica::Renderer::has_pending_ticket)

      // M0 probe
      .def(
          "run_m0_probe",
          [](simoptica::Renderer& self,
             std::vector<simoptica::CameraSpec> views,
             simoptica::RenderBudget budget,
             uint32_t frame_index) {
            simoptica::ProbeBatchResult res;
            {
              py::gil_scoped_release release;
              res = self.run_m0_probe(views, budget, frame_index);
            }
            py::list rgb_list;
            for (const auto& buf : res.rgb_images) {
              py::array_t<uint8_t> arr({static_cast<py::ssize_t>(res.height),
                                        static_cast<py::ssize_t>(res.width),
                                        static_cast<py::ssize_t>(3)});
              std::memcpy(arr.mutable_data(), buf.data(), buf.size());
              rgb_list.append(std::move(arr));
            }
            py::dict out;
            out["rgb"] = std::move(rgb_list);
            out["width"] = res.width;
            out["height"] = res.height;
            out["timing"] = res.timing;
            out["timeline_value"] = res.timeline_value;
            return out;
          },
          py::arg("views"), py::arg("budget") = simoptica::RenderBudget{}, py::arg("frame_index") = 0)
      .def(
          "export_cuda_view",
          [](simoptica::Renderer& self, uint32_t view_index, uint64_t cuda_stream) {
            return CudaViewHandle(self.export_cuda_view(view_index, cuda_stream));
          },
          py::arg("view_index"), py::arg("cuda_stream") = 0);

  m.def(
      "rgb_to_rgba",
      [](const py::array& rgb_raw, uint8_t alpha) {
        if (!rgb_raw.dtype().is(py::dtype::of<uint8_t>())) {
          throw std::invalid_argument("rgb_to_rgba expects uint8 dtype.");
        }
        if (rgb_raw.ndim() != 3 || rgb_raw.shape(2) != 3) {
          throw std::invalid_argument("rgb_to_rgba expects (H, W, 3) uint8 array.");
        }
        auto rgb = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>(rgb_raw);
        const py::ssize_t h = rgb.shape(0);
        const py::ssize_t w = rgb.shape(1);
        if (h < 0 || w < 0) {
          throw std::invalid_argument("rgb_to_rgba expects non-negative dimensions.");
        }
        const size_t n_px = static_cast<size_t>(h) * static_cast<size_t>(w);
        py::array_t<uint8_t> rgba({h, w, static_cast<py::ssize_t>(4)});
        const uint8_t* src = rgb.data();
        uint32_t* dst = reinterpret_cast<uint32_t*>(rgba.mutable_data());
        const uint32_t a_shift = static_cast<uint32_t>(alpha) << 24;
        {
          py::gil_scoped_release release;
          size_t i = 0;
          for (; i + 4 <= n_px; i += 4) {
            const uint8_t* s = src + i * 3;
            dst[i + 0] = static_cast<uint32_t>(s[0]) | (static_cast<uint32_t>(s[1]) << 8) |
                         (static_cast<uint32_t>(s[2]) << 16) | a_shift;
            dst[i + 1] = static_cast<uint32_t>(s[3]) | (static_cast<uint32_t>(s[4]) << 8) |
                         (static_cast<uint32_t>(s[5]) << 16) | a_shift;
            dst[i + 2] = static_cast<uint32_t>(s[6]) | (static_cast<uint32_t>(s[7]) << 8) |
                         (static_cast<uint32_t>(s[8]) << 16) | a_shift;
            dst[i + 3] = static_cast<uint32_t>(s[9]) | (static_cast<uint32_t>(s[10]) << 8) |
                         (static_cast<uint32_t>(s[11]) << 16) | a_shift;
          }
          for (; i < n_px; ++i) {
            const uint8_t* s = src + i * 3;
            dst[i] = static_cast<uint32_t>(s[0]) | (static_cast<uint32_t>(s[1]) << 8) |
                     (static_cast<uint32_t>(s[2]) << 16) | a_shift;
          }
        }
        return rgba;
      },
      py::arg("rgb"), py::arg("alpha") = 255,
      "Fast C++ RGB8 -> RGBA8 packing (little-endian uint32 writes).");

  m.def("shutdown_runtime", &simoptica::rhi::BackendRuntime::shutdown_all,
        "Explicitly shut down all cached process-level BackendRuntime instances.");

  py::module_::import("atexit").attr("register")(m.attr("shutdown_runtime"));
}
