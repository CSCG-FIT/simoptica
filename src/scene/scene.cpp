// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#include "simoptica/scene/scene.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
#define TINYGLTF_NOEXCEPTION
#define TINYGLTF_USE_CPP14
#include <tiny_gltf.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>

#include "simoptica/rhi/vk_check.hpp"

namespace simoptica {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDegToRad = kPi / 180.0f;

// Standard CIE 1931 xy chromaticity from Planckian CCT (Kang et al. 2002) + Duv offset in CIE 1960 uv
void planckian_xy_with_duv(double T, double duv, double& out_x, double& out_y) {
  T = std::clamp(T, 1667.0, 25000.0);
  double x = 0.0;
  if (T <= 4000.0) {
    x = -0.2661239e9 / (T * T * T) - 0.2343589e6 / (T * T) + 0.8776956e3 / T + 0.179910;
  } else {
    x = -3.0258469e9 / (T * T * T) + 2.1070379e6 / (T * T) + 0.2226347e3 / T + 0.240390;
  }
  double y = 0.0;
  if (T <= 2222.0) {
    y = -1.1063814 * x * x * x - 1.34811020 * x * x + 2.18555832 * x - 0.20219683;
  } else if (T <= 4000.0) {
    y = -0.9549476 * x * x * x - 1.37418593 * x * x + 2.09137015 * x - 0.16748867;
  } else {
    y = 3.0817580 * x * x * x - 5.87338670 * x * x + 3.75112997 * x - 0.37001483;
  }

  if (std::abs(duv) > 1e-9) {
    // Convert (x, y) to CIE 1960 (u, v) and offset along isothermal normal
    auto xy_to_uv = [](double cx, double cy, double& u, double& v) {
      double d = -2.0 * cx + 12.0 * cy + 3.0;
      u = 4.0 * cx / d;
      v = 6.0 * cy / d;
    };
    double u0, v0, u1, v1;
    xy_to_uv(x, y, u0, v0);
    bool step_back = (T >= 24999.0);
    double T2 = step_back ? (T - 1.0) : (T + 1.0);
    double x2, y2;
    planckian_xy_with_duv(T2, 0.0, x2, y2);
    xy_to_uv(x2, y2, u1, v1);
    double tu = step_back ? (u0 - u1) : (u1 - u0);
    double tv = step_back ? (v0 - v1) : (v1 - v0);
    double len = std::hypot(tu, tv);
    if (len > 1e-12) {
      // Normal pointing toward green (+Duv)
      double nu = -tv / len;
      double nv = tu / len;
      if (nv < 0.0) {
        nu = -nu;
        nv = -nv;
      }
      double u = u0 + duv * nu;
      double v = v0 + duv * nv;
      double denom = 2.0 * u - 8.0 * v + 4.0;
      x = 3.0 * u / denom;
      y = 2.0 * v / denom;
    }
  }
  out_x = x;
  out_y = y;
}

}  // namespace

void compute_white_balance_matrix(float temperature_kelvin, float tint_duv, float out_rows[3][3]) {
  double src_x, src_y;
  planckian_xy_with_duv(static_cast<double>(temperature_kelvin), static_cast<double>(tint_duv), src_x, src_y);
  // Reference D65 white point (CIE 1931)
  constexpr double dst_x = 0.31271;
  constexpr double dst_y = 0.32902;

  glm::dvec3 src_XYZ(src_x / src_y, 1.0, (1.0 - src_x - src_y) / src_y);
  glm::dvec3 dst_XYZ(dst_x / dst_y, 1.0, (1.0 - dst_x - dst_y) / dst_y);

  // Bradford cone response matrix (row-major written as transpose for glm column-major)
  const glm::dmat3 M_bradford = glm::transpose(glm::dmat3(
       0.8951000,  0.2664000, -0.1614000,
      -0.7502000,  1.7135000,  0.0367000,
       0.0389000, -0.0685000,  1.0296000));
  const glm::dmat3 M_bradford_inv = glm::inverse(M_bradford);

  const glm::dmat3 srgb_to_xyz = glm::transpose(glm::dmat3(
      0.4124564, 0.3575761, 0.1804375,
      0.2126729, 0.7151522, 0.0721750,
      0.0193339, 0.1191920, 0.9503041));
  const glm::dmat3 xyz_to_srgb = glm::inverse(srgb_to_xyz);

  glm::dvec3 src_cone = M_bradford * src_XYZ;
  glm::dvec3 dst_cone = M_bradford * dst_XYZ;
  glm::dmat3 scale(0.0);
  scale[0][0] = dst_cone.x / std::max(src_cone.x, 1e-6);
  scale[1][1] = dst_cone.y / std::max(src_cone.y, 1e-6);
  scale[2][2] = dst_cone.z / std::max(src_cone.z, 1e-6);

  glm::dmat3 adapt = xyz_to_srgb * M_bradford_inv * scale * M_bradford * srgb_to_xyz;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out_rows[r][c] = static_cast<float>(adapt[c][r]);  // glm is column-major [col][row]
    }
  }
}

namespace scene {

namespace {

bool is_valid_affine_invertible_mat4(const std::array<float, 16>& m) {
  for (float v : m) {
    if (!std::isfinite(v)) return false;
  }
  // Column-major bottom row is indices 3, 7, 11, 15 -- must be affine (0, 0, 0, 1)
  if (std::abs(m[3]) > 1e-4f || std::abs(m[7]) > 1e-4f || std::abs(m[11]) > 1e-4f ||
      std::abs(m[15] - 1.0f) > 1e-4f) {
    return false;
  }
  glm::mat3 m3(m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]);
  return std::abs(glm::determinant(m3)) > 1e-12f;
}

void validate_mesh_geometry_data(const std::vector<GpuVertex>& verts,
                                 const std::vector<uint32_t>& indices,
                                 uint32_t active_triangle_count) {
  if (verts.empty() || active_triangle_count == 0) {
    throw std::invalid_argument("Mesh geometry must have non-empty vertices and at least one triangle.");
  }
  const uint64_t req_indices = static_cast<uint64_t>(active_triangle_count) * 3ull;
  if (indices.size() < req_indices) {
    throw std::invalid_argument("Mesh index count is smaller than active_triangle_count * 3.");
  }
  for (size_t i = 0; i < verts.size(); ++i) {
    const auto& v = verts[i];
    if (!std::isfinite(v.px) || !std::isfinite(v.py) || !std::isfinite(v.pz) ||
        !std::isfinite(v.nx) || !std::isfinite(v.ny) || !std::isfinite(v.nz) ||
        !std::isfinite(v.u) || !std::isfinite(v.v)) {
      throw std::invalid_argument("Mesh vertex contains non-finite value at index " + std::to_string(i));
    }
  }
  const uint32_t vcount = static_cast<uint32_t>(verts.size());
  for (uint64_t i = 0; i < req_indices; ++i) {
    if (indices[static_cast<size_t>(i)] >= vcount) {
      throw std::invalid_argument("Mesh triangle index out of bounds: " +
                                  std::to_string(indices[static_cast<size_t>(i)]) + " >= " +
                                  std::to_string(vcount));
    }
  }
}

// Bounds-checked, component-aware glTF 2.0 float accessor decoder (supports normalized ints & sparse overlays)
std::vector<float> decode_gltf_accessor_floats(const tinygltf::Model& model, int acc_idx, int expected_comps) {
  if (acc_idx < 0 || acc_idx >= static_cast<int>(model.accessors.size())) {
    throw std::runtime_error("glTF: accessor index out of bounds.");
  }
  const auto& acc = model.accessors[acc_idx];
  const int comps = tinygltf::GetNumComponentsInType(acc.type);
  if (comps != expected_comps) {
    throw std::runtime_error("glTF: accessor component count mismatch.");
  }
  const int comp_sz = tinygltf::GetComponentSizeInBytes(acc.componentType);
  if (comp_sz <= 0) {
    throw std::runtime_error("glTF: unsupported accessor component type.");
  }

  auto read_comp = [&](const uint8_t* ptr) -> float {
    switch (acc.componentType) {
      case TINYGLTF_COMPONENT_TYPE_FLOAT: {
        float v = 0.0f;
        std::memcpy(&v, ptr, sizeof(float));
        return v;
      }
      case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE: {
        uint8_t v = *ptr;
        return acc.normalized ? (static_cast<float>(v) / 255.0f) : static_cast<float>(v);
      }
      case TINYGLTF_COMPONENT_TYPE_BYTE: {
        int8_t v = static_cast<int8_t>(*ptr);
        return acc.normalized ? std::max(static_cast<float>(v) / 127.0f, -1.0f) : static_cast<float>(v);
      }
      case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT: {
        uint16_t v = 0;
        std::memcpy(&v, ptr, sizeof(uint16_t));
        return acc.normalized ? (static_cast<float>(v) / 65535.0f) : static_cast<float>(v);
      }
      case TINYGLTF_COMPONENT_TYPE_SHORT: {
        int16_t v = 0;
        std::memcpy(&v, ptr, sizeof(int16_t));
        return acc.normalized ? std::max(static_cast<float>(v) / 32767.0f, -1.0f) : static_cast<float>(v);
      }
      default:
        throw std::runtime_error("glTF: unsupported float attribute component type.");
    }
  };

  std::vector<float> out(acc.count * static_cast<size_t>(comps), 0.0f);
  const size_t elem_bytes = static_cast<size_t>(comps) * static_cast<size_t>(comp_sz);

  if (acc.bufferView >= 0) {
    if (acc.bufferView >= static_cast<int>(model.bufferViews.size())) {
      throw std::runtime_error("glTF: bufferView index out of bounds.");
    }
    const auto& bv = model.bufferViews[acc.bufferView];
    if (bv.buffer < 0 || bv.buffer >= static_cast<int>(model.buffers.size())) {
      throw std::runtime_error("glTF: buffer index out of bounds.");
    }
    const auto& buf = model.buffers[bv.buffer];
    const size_t stride = (bv.byteStride != 0) ? bv.byteStride : elem_bytes;
    const size_t base = bv.byteOffset + acc.byteOffset;
    if (acc.count > 0 && (base + (acc.count - 1) * stride + elem_bytes > buf.data.size())) {
      throw std::runtime_error("glTF: accessor exceeds buffer bounds.");
    }
    for (size_t i = 0; i < acc.count; ++i) {
      const uint8_t* p = buf.data.data() + base + i * stride;
      for (int c = 0; c < comps; ++c) {
        out[i * comps + c] = read_comp(p + static_cast<size_t>(c) * comp_sz);
      }
    }
  }

  if (acc.sparse.isSparse && acc.sparse.count > 0) {
    const auto& sp = acc.sparse;
    if (sp.indices.bufferView < 0 || sp.indices.bufferView >= static_cast<int>(model.bufferViews.size()) ||
        sp.values.bufferView < 0 || sp.values.bufferView >= static_cast<int>(model.bufferViews.size())) {
      throw std::runtime_error("glTF: invalid sparse accessor bufferView.");
    }
    const auto& ibv = model.bufferViews[sp.indices.bufferView];
    const auto& vbv = model.bufferViews[sp.values.bufferView];
    if (ibv.buffer < 0 || ibv.buffer >= static_cast<int>(model.buffers.size()) ||
        vbv.buffer < 0 || vbv.buffer >= static_cast<int>(model.buffers.size())) {
      throw std::runtime_error("glTF: invalid sparse accessor buffer.");
    }
    const auto& ibuf = model.buffers[ibv.buffer];
    const auto& vbuf = model.buffers[vbv.buffer];
    const int idx_sz = tinygltf::GetComponentSizeInBytes(sp.indices.componentType);
    if (idx_sz <= 0) throw std::runtime_error("glTF: invalid sparse index componentType.");
    const size_t ibase = ibv.byteOffset + sp.indices.byteOffset;
    const size_t vbase = vbv.byteOffset + sp.values.byteOffset;
    if (ibase + static_cast<size_t>(sp.count) * idx_sz > ibuf.data.size() ||
        vbase + static_cast<size_t>(sp.count) * elem_bytes > vbuf.data.size()) {
      throw std::runtime_error("glTF: sparse accessor exceeds buffer bounds.");
    }
    for (int k = 0; k < sp.count; ++k) {
      const uint8_t* ip = ibuf.data.data() + ibase + static_cast<size_t>(k) * idx_sz;
      uint32_t dst_idx = 0;
      if (sp.indices.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE) {
        dst_idx = *ip;
      } else if (sp.indices.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT) {
        uint16_t u16 = 0;
        std::memcpy(&u16, ip, 2);
        dst_idx = u16;
      } else if (sp.indices.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT) {
        std::memcpy(&dst_idx, ip, 4);
      } else {
        throw std::runtime_error("glTF: unsupported sparse index componentType.");
      }
      if (dst_idx >= acc.count) {
        throw std::runtime_error("glTF: sparse index out of accessor count.");
      }
      const uint8_t* vp = vbuf.data.data() + vbase + static_cast<size_t>(k) * elem_bytes;
      for (int c = 0; c < comps; ++c) {
        out[static_cast<size_t>(dst_idx) * comps + c] = read_comp(vp + static_cast<size_t>(c) * comp_sz);
      }
    }
  }
  return out;
}

std::vector<uint32_t> decode_gltf_indices(const tinygltf::Model& model, int acc_idx) {
  if (acc_idx < 0 || acc_idx >= static_cast<int>(model.accessors.size())) {
    throw std::runtime_error("glTF: index accessor out of bounds.");
  }
  const auto& acc = model.accessors[acc_idx];
  if (acc.bufferView < 0 || acc.bufferView >= static_cast<int>(model.bufferViews.size())) {
    throw std::runtime_error("glTF: index bufferView out of bounds.");
  }
  const auto& bv = model.bufferViews[acc.bufferView];
  if (bv.buffer < 0 || bv.buffer >= static_cast<int>(model.buffers.size())) {
    throw std::runtime_error("glTF: index buffer out of bounds.");
  }
  const auto& buf = model.buffers[bv.buffer];
  const int comp_sz = tinygltf::GetComponentSizeInBytes(acc.componentType);
  if (comp_sz <= 0) throw std::runtime_error("glTF: invalid index componentType.");
  const size_t stride = (bv.byteStride != 0) ? bv.byteStride : static_cast<size_t>(comp_sz);
  const size_t base = bv.byteOffset + acc.byteOffset;
  if (acc.count > 0 && base + (acc.count - 1) * stride + static_cast<size_t>(comp_sz) > buf.data.size()) {
    throw std::runtime_error("glTF: index accessor exceeds buffer bounds.");
  }
  std::vector<uint32_t> out(acc.count);
  for (size_t i = 0; i < acc.count; ++i) {
    const uint8_t* p = buf.data.data() + base + i * stride;
    if (acc.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT) {
      std::memcpy(&out[i], p, 4);
    } else if (acc.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT) {
      uint16_t u16 = 0;
      std::memcpy(&u16, p, 2);
      out[i] = u16;
    } else if (acc.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE) {
      out[i] = *p;
    } else {
      throw std::runtime_error("glTF: unsupported index componentType.");
    }
  }
  return out;
}

std::vector<uint8_t> expand_to_rgba8(const uint8_t* pixels, uint32_t w, uint32_t h, uint32_t channels) {
  const size_t n = static_cast<size_t>(w) * h;
  std::vector<uint8_t> rgba(n * 4u, 255u);
  if (channels == 4) {
    std::memcpy(rgba.data(), pixels, n * 4u);
  } else if (channels == 3) {
    for (size_t i = 0; i < n; ++i) {
      rgba[i * 4 + 0] = pixels[i * 3 + 0];
      rgba[i * 4 + 1] = pixels[i * 3 + 1];
      rgba[i * 4 + 2] = pixels[i * 3 + 2];
      rgba[i * 4 + 3] = 255;
    }
  } else if (channels == 1) {
    for (size_t i = 0; i < n; ++i) {
      uint8_t v = pixels[i];
      rgba[i * 4 + 0] = v;
      rgba[i * 4 + 1] = v;
      rgba[i * 4 + 2] = v;
      rgba[i * 4 + 3] = 255;
    }
  } else {
    throw std::invalid_argument("Unsupported texture channel count (expected 1, 3, or 4).");
  }
  return rgba;
}

glm::vec3 euler_deg_to_spot_dir(const std::array<float, 3>& rot_deg) {
  // Standard glTF/Y-up XYZ Euler rotation applied to default forward -Z
  glm::mat4 rx = glm::rotate(glm::mat4(1.0f), rot_deg[0] * kDegToRad, glm::vec3(1, 0, 0));
  glm::mat4 ry = glm::rotate(glm::mat4(1.0f), rot_deg[1] * kDegToRad, glm::vec3(0, 1, 0));
  glm::mat4 rz = glm::rotate(glm::mat4(1.0f), rot_deg[2] * kDegToRad, glm::vec3(0, 0, 1));
  glm::mat4 m = rz * ry * rx;
  glm::vec3 d = glm::vec3(m * glm::vec4(0.0f, 0.0f, -1.0f, 0.0f));
  float len = glm::length(d);
  return (len > 1e-6f) ? (d / len) : glm::vec3(0.0f, -1.0f, 0.0f);
}

double corner_angle_rad(const glm::dvec3& a, const glm::dvec3& b) {
  const double la = glm::length(a);
  const double lb = glm::length(b);
  if (la <= 1e-15 || lb <= 1e-15) return 0.0;
  const double c = std::clamp(glm::dot(a, b) / (la * lb), -1.0, 1.0);
  return std::acos(c);
}

void compute_flat_or_smooth_normals(std::vector<GpuVertex>& verts, const std::vector<uint32_t>& indices) {
  std::vector<glm::dvec3> acc(verts.size(), glm::dvec3(0.0));
  const size_t tri_count = indices.size() / 3u;
  for (size_t t = 0; t < tri_count; ++t) {
    uint32_t i0 = indices[t * 3 + 0];
    uint32_t i1 = indices[t * 3 + 1];
    uint32_t i2 = indices[t * 3 + 2];
    if (i0 >= verts.size() || i1 >= verts.size() || i2 >= verts.size()) continue;
    glm::dvec3 p0(verts[i0].px, verts[i0].py, verts[i0].pz);
    glm::dvec3 p1(verts[i1].px, verts[i1].py, verts[i1].pz);
    glm::dvec3 p2(verts[i2].px, verts[i2].py, verts[i2].pz);
    glm::dvec3 e01 = p1 - p0;
    glm::dvec3 e02 = p2 - p0;
    glm::dvec3 cr = glm::cross(e01, e02);
    double len = glm::length(cr);
    if (len <= 1e-20) continue;
    glm::dvec3 n = cr / len;
    double area = 0.5 * len;
    acc[i0] += n * (area * corner_angle_rad(e01, e02));
    acc[i1] += n * (area * corner_angle_rad(p0 - p1, p2 - p1));
    acc[i2] += n * (area * corner_angle_rad(p0 - p2, p1 - p2));
  }
  for (size_t i = 0; i < verts.size(); ++i) {
    double l = glm::length(acc[i]);
    glm::vec3 n = (l > 1e-20) ? glm::vec3(acc[i] / l) : glm::vec3(0.0f, 1.0f, 0.0f);
    verts[i].nx = n.x;
    verts[i].ny = n.y;
    verts[i].nz = n.z;
  }
}

// Generate vertex normals for glTF primitives lacking NORMAL according to MissingNormalMode.
// Uses welded spatial edges + per-corner Union-Find smoothing groups (O(F log F)),
// double-precision interior-angle weighting, and exact smoothing-group vertex deduplication
// so UV seams smooth cleanly without introducing crease seams or quadratic pole cost.
void generate_missing_normals(std::vector<GpuVertex>& verts,
                              std::vector<uint32_t>& indices,
                              MissingNormalMode mode,
                              float crease_deg) {
  if (mode == MissingNormalMode::Flat) {
    // Keep zero vertex normals so evaluate_surface() uses exact geometric face normals (glTF 2.0 §3.7.2.1).
    return;
  }
  if (mode == MissingNormalMode::CreaseSmooth && crease_deg <= 0.0f) {
    // 0-degree crease angle splits every non-coplanar edge -> exact flat geometric normals.
    return;
  }
  const size_t tri_count = indices.size() / 3u;
  if (verts.empty() || tri_count == 0 || tri_count > (UINT32_MAX / 3u)) return;

  // Guard against malformed geometry (add_mesh() will throw with full validation message).
  for (const auto& v : verts) {
    if (!std::isfinite(v.px) || !std::isfinite(v.py) || !std::isfinite(v.pz)) return;
  }
  const uint32_t orig_vcount = static_cast<uint32_t>(verts.size());
  const size_t corner_count = tri_count * 3u;
  for (size_t ci = 0; ci < corner_count; ++ci) {
    if (indices[ci] >= orig_vcount) return;
  }

  std::vector<glm::dvec3> tri_n(tri_count, glm::dvec3(0.0));
  std::vector<double> tri_area(tri_count, 0.0);
  std::vector<std::array<double, 3>> tri_ang(tri_count, {0.0, 0.0, 0.0});
  std::vector<uint8_t> tri_valid(tri_count, 0u);
  for (size_t t = 0; t < tri_count; ++t) {
    const uint32_t i0 = indices[t * 3 + 0];
    const uint32_t i1 = indices[t * 3 + 1];
    const uint32_t i2 = indices[t * 3 + 2];
    const glm::dvec3 p0(verts[i0].px, verts[i0].py, verts[i0].pz);
    const glm::dvec3 p1(verts[i1].px, verts[i1].py, verts[i1].pz);
    const glm::dvec3 p2(verts[i2].px, verts[i2].py, verts[i2].pz);
    const glm::dvec3 e01 = p1 - p0;
    const glm::dvec3 e02 = p2 - p0;
    const glm::dvec3 cr = glm::cross(e01, e02);
    const double len = glm::length(cr);
    if (len > 1e-20) {
      tri_n[t] = cr / len;
      tri_area[t] = 0.5 * len;
      tri_valid[t] = 1u;
      tri_ang[t][0] = corner_angle_rad(e01, e02);
      tri_ang[t][1] = corner_angle_rad(p0 - p1, p2 - p1);
      tri_ang[t][2] = corner_angle_rad(p0 - p2, p1 - p2);
    }
  }

  // Map vertices to canonical spatial position IDs so UV-split/unwelded seams share welded edges.
  struct PosKey {
    uint32_t x, y, z;
    bool operator==(const PosKey&) const = default;
  };
  struct PosKeyHash {
    size_t operator()(const PosKey& k) const noexcept {
      uint64_t h = static_cast<uint64_t>(k.x) * 0x9E3779B185EBCA87ull;
      h ^= static_cast<uint64_t>(k.y) * 0xC2B2AE3D27D4EB4Full;
      h ^= static_cast<uint64_t>(k.z) * 0x165667B19E3779F9ull;
      h ^= (h >> 33);
      return static_cast<size_t>(h);
    }
  };
  auto canon_bits = [](float f) -> uint32_t {
    if (f == 0.0f) f = 0.0f;  // canonicalize -0.0f -> +0.0f
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    return bits;
  };

  std::unordered_map<PosKey, uint32_t, PosKeyHash> pos_map;
  pos_map.reserve(orig_vcount);
  std::vector<uint32_t> vert_pos_id(orig_vcount, 0u);
  uint32_t num_pos = 0;
  for (uint32_t vi = 0; vi < orig_vcount; ++vi) {
    PosKey key{canon_bits(verts[vi].px), canon_bits(verts[vi].py), canon_bits(verts[vi].pz)};
    auto [it, inserted] = pos_map.emplace(key, num_pos);
    if (inserted) {
      ++num_pos;
    }
    vert_pos_id[vi] = it->second;
  }

  std::vector<glm::vec3> corner_normals(corner_count, glm::vec3(0.0f));
  std::vector<uint32_t> corner_group_key(corner_count, UINT32_MAX);

  if (mode == MissingNormalMode::Smooth) {
    // Unconditional smooth across all incident faces sharing a canonical spatial position (O(F)).
    std::vector<glm::dvec3> pos_acc(num_pos, glm::dvec3(0.0));
    for (size_t t = 0; t < tri_count; ++t) {
      if (!tri_valid[t]) continue;
      for (uint32_t c = 0; c < 3u; ++c) {
        const uint32_t pid = vert_pos_id[indices[t * 3u + c]];
        pos_acc[pid] += tri_n[t] * (tri_area[t] * tri_ang[t][c]);
      }
    }
    std::vector<glm::vec3> pos_nrm(num_pos, glm::vec3(0.0f));
    std::vector<uint8_t> pos_valid(num_pos, 0u);
    for (uint32_t p = 0; p < num_pos; ++p) {
      const double len = glm::length(pos_acc[p]);
      if (len > 1e-20) {
        pos_nrm[p] = glm::vec3(pos_acc[p] / len);
        pos_valid[p] = 1u;
      }
    }
    for (size_t t = 0; t < tri_count; ++t) {
      for (uint32_t c = 0; c < 3u; ++c) {
        const size_t ci = t * 3u + c;
        const uint32_t pid = vert_pos_id[indices[ci]];
        if (pos_valid[pid]) {
          corner_normals[ci] = pos_nrm[pid];
          corner_group_key[ci] = pid;
        } else if (tri_valid[t]) {
          corner_normals[ci] = glm::vec3(tri_n[t]);
          corner_group_key[ci] = UINT32_MAX;
        }
      }
    }
  } else {
    // MissingNormalMode::CreaseSmooth:
    // Build welded undirected spatial edges and union adjacent triangle corners across edges
    // whose dihedral angle is strictly less than crease_deg (dot > cos(crease_deg)).
    const double clamped_deg = std::clamp(static_cast<double>(crease_deg), 0.0, 180.0);
    const double cos_thresh = std::cos(clamped_deg * (3.14159265358979323846 / 180.0));

    struct EdgeUse {
      uint32_t u;         // min(pos_a, pos_b)
      uint32_t v;         // max(pos_a, pos_b)
      uint32_t tri;
      uint8_t corner_u;   // corner index (0..2) at spatial position u
      uint8_t corner_v;   // corner index (0..2) at spatial position v
    };
    std::vector<EdgeUse> edges;
    edges.reserve(tri_count * 3u);
    for (size_t t = 0; t < tri_count; ++t) {
      if (!tri_valid[t]) continue;
      const uint32_t p[3] = {
          vert_pos_id[indices[t * 3u + 0u]],
          vert_pos_id[indices[t * 3u + 1u]],
          vert_pos_id[indices[t * 3u + 2u]],
      };
      for (uint8_t e = 0; e < 3u; ++e) {
        const uint8_t c0 = e;
        const uint8_t c1 = static_cast<uint8_t>((e + 1u) % 3u);
        if (p[c0] == p[c1]) continue;
        if (p[c0] < p[c1]) {
          edges.push_back({p[c0], p[c1], static_cast<uint32_t>(t), c0, c1});
        } else {
          edges.push_back({p[c1], p[c0], static_cast<uint32_t>(t), c1, c0});
        }
      }
    }
    std::sort(edges.begin(), edges.end(), [](const EdgeUse& a, const EdgeUse& b) {
      if (a.u != b.u) return a.u < b.u;
      if (a.v != b.v) return a.v < b.v;
      return a.tri < b.tri;
    });

    // Disjoint-Set Union (Union-Find) over all 3 * tri_count triangle corners.
    std::vector<uint32_t> parent(corner_count);
    for (size_t ci = 0; ci < corner_count; ++ci) parent[ci] = static_cast<uint32_t>(ci);
    auto dsu_find = [&](uint32_t x) -> uint32_t {
      while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
      }
      return x;
    };
    auto dsu_unite = [&](uint32_t a, uint32_t b) {
      uint32_t ra = dsu_find(a);
      uint32_t rb = dsu_find(b);
      if (ra != rb) {
        if (ra < rb) parent[rb] = ra;
        else parent[ra] = rb;
      }
    };

    size_t ei = 0;
    while (ei < edges.size()) {
      size_t ej = ei + 1u;
      while (ej < edges.size() && edges[ej].u == edges[ei].u && edges[ej].v == edges[ei].v) {
        ++ej;
      }
      const size_t deg = ej - ei;
      if (deg == 2u) {
        const auto& ea = edges[ei];
        const auto& eb = edges[ei + 1u];
        if (glm::dot(tri_n[ea.tri], tri_n[eb.tri]) > cos_thresh) {
          dsu_unite(ea.tri * 3u + ea.corner_u, eb.tri * 3u + eb.corner_u);
          dsu_unite(ea.tri * 3u + ea.corner_v, eb.tri * 3u + eb.corner_v);
        }
      } else if (deg > 2u && deg <= 8u) {
        // Handle small non-manifold T-junctions cleanly while keeping worst-case linear time.
        for (size_t a = ei; a < ej; ++a) {
          for (size_t b = a + 1u; b < ej; ++b) {
            if (glm::dot(tri_n[edges[a].tri], tri_n[edges[b].tri]) > cos_thresh) {
              dsu_unite(edges[a].tri * 3u + edges[a].corner_u, edges[b].tri * 3u + edges[b].corner_u);
              dsu_unite(edges[a].tri * 3u + edges[a].corner_v, edges[b].tri * 3u + edges[b].corner_v);
            }
          }
        }
      }
      ei = ej;
    }

    // Accumulate face-area * interior-angle weighted normals once per smoothing component (O(F)).
    // Area*angle preserves exact symmetry on triangulated quads while preventing tiny bevel strips
    // from warping large flat tabletops/trays.
    std::vector<glm::dvec3> comp_acc(corner_count, glm::dvec3(0.0));
    std::vector<uint32_t> corner_root(corner_count, 0u);
    for (size_t t = 0; t < tri_count; ++t) {
      for (uint32_t c = 0; c < 3u; ++c) {
        const size_t ci = t * 3u + c;
        const uint32_t root = dsu_find(static_cast<uint32_t>(ci));
        corner_root[ci] = root;
        if (tri_valid[t]) {
          comp_acc[root] += tri_n[t] * (tri_area[t] * tri_ang[t][c]);
        }
      }
    }

    for (size_t t = 0; t < tri_count; ++t) {
      for (uint32_t c = 0; c < 3u; ++c) {
        const size_t ci = t * 3u + c;
        if (!tri_valid[t]) continue;
        const uint32_t root = corner_root[ci];
        const double len = glm::length(comp_acc[root]);
        if (len > 1e-20) {
          corner_normals[ci] = glm::vec3(comp_acc[root] / len);
          corner_group_key[ci] = root;
        } else {
          corner_normals[ci] = glm::vec3(tri_n[t]);
          corner_group_key[ci] = UINT32_MAX;
        }
      }
    }
  }

  // Emit deduplicated vertices keyed strictly by (orig_vert_idx, smoothing_group_key).
  // Preserves UV seams while guaranteeing zero heuristic angular merging across hard edges.
  std::vector<GpuVertex> out_verts;
  out_verts.reserve(orig_vcount);
  std::vector<uint32_t> head(orig_vcount, UINT32_MAX);
  std::vector<uint32_t> next_variant;
  next_variant.reserve(orig_vcount);
  std::vector<uint32_t> variant_key;
  variant_key.reserve(orig_vcount);
  std::vector<uint32_t> out_indices(corner_count);

  for (size_t ci = 0; ci < corner_count; ++ci) {
    const uint32_t orig_vi = indices[ci];
    const uint32_t gkey = corner_group_key[ci];
    const glm::vec3 n = corner_normals[ci];

    uint32_t found = UINT32_MAX;
    if (gkey != UINT32_MAX) {
      for (uint32_t cur = head[orig_vi]; cur != UINT32_MAX; cur = next_variant[cur]) {
        if (variant_key[cur] == gkey) {
          found = cur;
          break;
        }
      }
    }
    if (found == UINT32_MAX) {
      found = static_cast<uint32_t>(out_verts.size());
      GpuVertex v = verts[orig_vi];
      v.nx = n.x;
      v.ny = n.y;
      v.nz = n.z;
      out_verts.push_back(v);
      next_variant.push_back(head[orig_vi]);
      variant_key.push_back(gkey);
      head[orig_vi] = found;
    }
    out_indices[ci] = found;
  }

  verts = std::move(out_verts);
  indices = std::move(out_indices);
}

}  // namespace

void AccelStructure::reset(const rhi::BackendRuntime& rt) noexcept {
  if (handle != VK_NULL_HANDLE) {
    rt.vk().vkDestroyAccelerationStructureKHR(rt.device(), handle, nullptr);
    handle = VK_NULL_HANDLE;
  }
  buffer.reset();
  device_address = 0;
}

SceneManager::SceneManager(std::shared_ptr<rhi::BackendRuntime> rt,
                           MissingNormalMode missing_normal_mode,
                           float missing_normal_crease_deg)
    : rt_(std::move(rt)),
      missing_normal_mode_(missing_normal_mode),
      missing_normal_crease_deg_(missing_normal_crease_deg) {
  if (!std::isfinite(missing_normal_crease_deg_) || missing_normal_crease_deg_ < 0.0f ||
      missing_normal_crease_deg_ > 180.0f) {
    throw std::invalid_argument("SceneManager: missing_normal_crease_deg must be finite and in [0, 180].");
  }
  try {
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.anisotropyEnable = rt_->has_sampler_anisotropy() ? VK_TRUE : VK_FALSE;
    sci.maxAnisotropy = rt_->has_sampler_anisotropy()
                            ? std::min(8.0f, rt_->limits().maxSamplerAnisotropy)
                            : 1.0f;
    sci.maxLod = VK_LOD_CLAMP_NONE;
    SIMOPTICA_VK_CHECK(rt_->vk().vkCreateSampler(rt_->device(), &sci, nullptr, &default_sampler_));

    create_fallback_texture();
    bindless_infos_.resize(kMaxBindlessTextures);
    for (auto& info : bindless_infos_) {
      info = {default_sampler_, fallback_white_image_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }
  } catch (...) {
    if (default_sampler_ != VK_NULL_HANDLE) {
      rt_->vk().vkDestroySampler(rt_->device(), default_sampler_, nullptr);
      default_sampler_ = VK_NULL_HANDLE;
    }
    fallback_white_image_.reset();
    throw;
  }
}

SceneManager::~SceneManager() noexcept {
  if (!rt_) return;
  rt_->wait_idle_noexcept();
  for (auto& slot : tlas_slots_) {
    slot.tlas.reset(*rt_);
    slot.instances_buf.reset();
    slot.as_size = 0;
    slot.last_use_timeline = 0;
  }
  for (auto& m : meshes_) {
    m.blas.reset(*rt_);
  }
  for (auto& r : retired_) {
    if (r.accel != VK_NULL_HANDLE) {
      rt_->vk().vkDestroyAccelerationStructureKHR(rt_->device(), r.accel, nullptr);
    }
  }
  retired_.clear();
  if (default_sampler_ != VK_NULL_HANDLE) {
    rt_->vk().vkDestroySampler(rt_->device(), default_sampler_, nullptr);
    default_sampler_ = VK_NULL_HANDLE;
  }
}

void SceneManager::create_fallback_texture() {
  fallback_white_image_ = rhi::Image2D(
      *rt_, 1, 1, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
}

void SceneManager::retire_buffer(rhi::Buffer&& buf, uint64_t timeline) {
  if (!buf.valid()) return;
  RetiredResource r;
  r.retire_timeline = timeline;
  r.buffer = std::move(buf);
  retired_.push_back(std::move(r));
}

void SceneManager::retire_image(rhi::Image2D&& img, uint64_t timeline) {
  if (!img.valid()) return;
  RetiredResource r;
  r.retire_timeline = timeline;
  r.image = std::move(img);
  retired_.push_back(std::move(r));
}

void SceneManager::retire_accel(AccelStructure& as, uint64_t timeline) {
  if (as.handle != VK_NULL_HANDLE || as.buffer.valid()) {
    RetiredResource r;
    r.retire_timeline = timeline;
    r.accel = as.handle;
    r.buffer = std::move(as.buffer);
    as.handle = VK_NULL_HANDLE;
    as.device_address = 0;
    retired_.push_back(std::move(r));
  }
}

void SceneManager::collect_garbage(uint64_t completed_timeline_value) {
  last_completed_timeline_ = std::max(last_completed_timeline_, completed_timeline_value);
  auto it = retired_.begin();
  while (it != retired_.end()) {
    if (it->retire_timeline <= completed_timeline_value) {
      if (it->accel != VK_NULL_HANDLE) {
        rt_->vk().vkDestroyAccelerationStructureKHR(rt_->device(), it->accel, nullptr);
      }
      it = retired_.erase(it);
    } else {
      ++it;
    }
  }
}

// ---------------------------------------------------------------------------
// Textures
// ---------------------------------------------------------------------------
namespace {
uint32_t calc_texture_mip_levels(VkPhysicalDevice phys, VkFormat fmt, uint32_t width, uint32_t height) {
  uint32_t max_dim = std::max(width, height);
  if (max_dim <= 1u) return 1u;
  VkFormatProperties props{};
  vkGetPhysicalDeviceFormatProperties(phys, fmt, &props);
  constexpr VkFormatFeatureFlags kMipFeatures =
      VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT |
      VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
  if ((props.optimalTilingFeatures & kMipFeatures) != kMipFeatures) {
    return 1u;
  }
  uint32_t levels = 1u;
  while (max_dim > 1u) {
    max_dim >>= 1u;
    ++levels;
  }
  return levels;
}
}  // namespace

TextureId SceneManager::create_texture(
    const uint8_t* pixels, uint32_t width, uint32_t height, uint32_t channels, bool srgb) {
  if (!pixels || width == 0 || height == 0) {
    throw std::invalid_argument("create_texture: invalid pixels or dimensions.");
  }
  // Allocate pixel copy & GPU image BEFORE mutating slot state (exception-safe, Codex M1 #17)
  std::vector<uint8_t> rgba = expand_to_rgba8(pixels, width, height, channels);
  VkFormat fmt = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
  uint32_t mips = calc_texture_mip_levels(rt_->physical_device(), fmt, width, height);
  VkImageUsageFlags tex_usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  if (mips > 1u) tex_usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  rhi::Image2D img(*rt_, width, height, fmt, tex_usage, VK_IMAGE_ASPECT_COLOR_BIT, mips);

  uint32_t slot = UINT32_MAX;
  for (uint32_t i = 0; i < textures_.size(); ++i) {
    if (!textures_[i].alive && !textures_[i].pending_destroy) {
      slot = i;
      break;
    }
  }
  if (slot == UINT32_MAX) {
    if (textures_.size() >= kMaxBindlessTextures) {
      throw std::runtime_error("create_texture: exceeded kMaxBindlessTextures limit.");
    }
    slot = static_cast<uint32_t>(textures_.size());
    textures_.emplace_back();
  }

  auto& rec = textures_[slot];
  rec.generation = ++next_generation_;
  rec.alive = true;
  rec.ref_count = 0;
  rec.pending_destroy = false;
  rec.width = width;
  rec.height = height;
  rec.srgb = srgb;
  rec.pending_pixels = std::move(rgba);
  rec.image = std::move(img);
  rec.dirty_upload = true;

  bindless_infos_[slot] = {default_sampler_, rec.image.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  textures_dirty_ = true;
  scene_revision_++;
  return TextureId::make(slot, rec.generation);
}

void SceneManager::update_texture(
    TextureId id, const uint8_t* pixels, uint32_t width, uint32_t height, uint32_t channels) {
  if (!id.valid() || id.slot() >= textures_.size()) {
    throw std::invalid_argument("update_texture: invalid TextureId.");
  }
  auto& rec = textures_[id.slot()];
  if (!rec.alive || rec.generation != id.generation()) {
    throw std::invalid_argument("update_texture: stale TextureId.");
  }
  if (!pixels || width == 0 || height == 0) {
    throw std::invalid_argument("update_texture: invalid pixels or dimensions.");
  }

  rec.pending_pixels = expand_to_rgba8(pixels, width, height, channels);
  if (width != rec.width || height != rec.height) {
    retire_image(std::move(rec.image), UINT64_MAX);  // will be reassigned timeline on next sync
    rec.width = width;
    rec.height = height;
    VkFormat fmt = rec.srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    uint32_t mips = calc_texture_mip_levels(rt_->physical_device(), fmt, width, height);
    VkImageUsageFlags tex_usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (mips > 1u) tex_usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    rec.image = rhi::Image2D(*rt_, width, height, fmt, tex_usage, VK_IMAGE_ASPECT_COLOR_BIT, mips);
    bindless_infos_[id.slot()] = {
        default_sampler_, rec.image.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    textures_dirty_ = true;
  }
  rec.dirty_upload = true;
  scene_revision_++;
}

void SceneManager::destroy_texture(TextureId id) {
  if (!id.valid() || id.slot() >= textures_.size()) return;
  auto& rec = textures_[id.slot()];
  if (!rec.alive || rec.generation != id.generation()) return;
  if (rec.ref_count > 0) {
    rec.pending_destroy = true;
    return;
  }
  rec.alive = false;
  rec.generation++;
  rec.pending_pixels.clear();
  retire_image(std::move(rec.image), UINT64_MAX);
  bindless_infos_[id.slot()] = {
      default_sampler_, fallback_white_image_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  textures_dirty_ = true;
  scene_revision_++;
}

int32_t SceneManager::resolve_texture_slot(TextureId id) const {
  if (!id.valid() || id.slot() >= textures_.size()) return -1;
  const auto& rec = textures_[id.slot()];
  if (!rec.alive || rec.generation != id.generation()) return -1;
  return static_cast<int32_t>(id.slot());
}

void SceneManager::inc_material_tex_refs(const MaterialSpec& spec, int delta) {
  TextureId tids[8] = {
      spec.base_color_texture,
      spec.normal_texture,
      spec.metallic_roughness_texture,
      spec.emissive_texture,
      spec.occlusion_texture,
      spec.transmission_texture,
      spec.clearcoat_texture,
      spec.clearcoat_roughness_texture,
  };
  for (TextureId tid : tids) {
    int32_t slot = resolve_texture_slot(tid);
    if (slot < 0) continue;
    auto& rec = textures_[slot];
    if (delta > 0) {
      rec.ref_count += static_cast<uint32_t>(delta);
    } else if (rec.ref_count > 0) {
      rec.ref_count -= 1;
      if (rec.ref_count == 0 && rec.pending_destroy) {
        rec.pending_destroy = false;
        destroy_texture(TextureId::make(static_cast<uint32_t>(slot), rec.generation));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------
MaterialId SceneManager::create_material(const MaterialSpec& spec) {
  uint32_t slot = UINT32_MAX;
  for (uint32_t i = 0; i < materials_.size(); ++i) {
    if (!materials_[i].alive) {
      slot = i;
      break;
    }
  }
  if (slot == UINT32_MAX) {
    slot = static_cast<uint32_t>(materials_.size());
    materials_.emplace_back();
  }
  auto& rec = materials_[slot];
  rec.generation = ++next_generation_;
  rec.alive = true;
  rec.spec = spec;
  inc_material_tex_refs(spec, +1);
  materials_dirty_ = true;
  scene_revision_++;
  return MaterialId::make(slot, rec.generation);
}

void SceneManager::update_material(MaterialId id, const MaterialSpec& spec) {
  if (!id.valid() || id.slot() >= materials_.size()) {
    throw std::invalid_argument("update_material: invalid MaterialId.");
  }
  auto& rec = materials_[id.slot()];
  if (!rec.alive || rec.generation != id.generation()) {
    throw std::invalid_argument("update_material: stale MaterialId.");
  }
  inc_material_tex_refs(spec, +1);
  inc_material_tex_refs(rec.spec, -1);
  rec.spec = spec;
  materials_dirty_ = true;
  scene_revision_++;
}

void SceneManager::destroy_material(MaterialId id) {
  if (!id.valid() || id.slot() >= materials_.size()) return;
  auto& rec = materials_[id.slot()];
  if (!rec.alive || rec.generation != id.generation()) return;
  inc_material_tex_refs(rec.spec, -1);
  rec.alive = false;
  rec.generation++;
  materials_dirty_ = true;
  scene_revision_++;
}

// ---------------------------------------------------------------------------
// Meshes & GLB Loader
// ---------------------------------------------------------------------------
MeshId SceneManager::add_mesh(const std::vector<GpuVertex>& vertices,
                              const std::vector<uint32_t>& indices,
                              MaterialId material_id,
                              bool dynamic) {
  if (indices.size() < 3 || (indices.size() % 3) != 0) {
    throw std::invalid_argument("add_mesh: requires triangle indices (count >= 3 and multiple of 3).");
  }
  validate_mesh_geometry_data(vertices, indices, static_cast<uint32_t>(indices.size() / 3u));
  if (!material_id.valid() || material_id.slot() >= materials_.size() ||
      !materials_[material_id.slot()].alive ||
      materials_[material_id.slot()].generation != material_id.generation()) {
    throw std::invalid_argument("add_mesh: invalid MaterialId.");
  }

  uint32_t slot = UINT32_MAX;
  for (uint32_t i = 0; i < meshes_.size(); ++i) {
    if (!meshes_[i].alive) {
      slot = i;
      break;
    }
  }
  if (slot == UINT32_MAX) {
    slot = static_cast<uint32_t>(meshes_.size());
    meshes_.emplace_back();
  }

  auto& rec = meshes_[slot];
  rec.generation = ++next_generation_;
  rec.alive = true;
  rec.dynamic = dynamic;
  rec.material_id = material_id;
  rec.topology_revision++;
  rec.vertex_revision = 1;
  rec.cpu_vertices = vertices;
  rec.cpu_prev_vertices.clear();
  rec.cpu_indices = indices;
  rec.active_triangle_count = static_cast<uint32_t>(indices.size() / 3u);
  rec.has_prev_verts = false;
  rec.dirty_upload = true;
  rec.dirty_rebuild = true;
  rec.dirty_refit = false;

  instances_dirty_ = true;
  scene_revision_++;
  return MeshId::make(slot, rec.generation);
}

void SceneManager::update_mesh_vertices(
    MeshId id, const float* positions_xyz, const float* normals_xyz, uint32_t vertex_count) {
  if (!id.valid() || id.slot() >= meshes_.size()) {
    throw std::invalid_argument("update_mesh_vertices: invalid MeshId.");
  }
  auto& rec = meshes_[id.slot()];
  if (!rec.alive || rec.generation != id.generation()) {
    throw std::invalid_argument("update_mesh_vertices: stale MeshId.");
  }
  if (!positions_xyz || vertex_count != rec.cpu_vertices.size()) {
    throw std::invalid_argument("update_mesh_vertices: vertex_count mismatch.");
  }
  // Preflight finite validation before mutating mesh state
  for (uint32_t i = 0; i < vertex_count * 3u; ++i) {
    if (!std::isfinite(positions_xyz[i])) {
      throw std::invalid_argument("update_mesh_vertices: non-finite position.");
    }
    if (normals_xyz && !std::isfinite(normals_xyz[i])) {
      throw std::invalid_argument("update_mesh_vertices: non-finite normal.");
    }
  }

  // Save previous frame vertex positions for exact per-camera motion vectors on refit meshes
  rec.cpu_prev_vertices = rec.cpu_vertices;
  rec.has_prev_verts = true;
  rec.vertex_revision++;
  for (uint32_t i = 0; i < vertex_count; ++i) {
    rec.cpu_vertices[i].px = positions_xyz[i * 3 + 0];
    rec.cpu_vertices[i].py = positions_xyz[i * 3 + 1];
    rec.cpu_vertices[i].pz = positions_xyz[i * 3 + 2];
    if (normals_xyz) {
      rec.cpu_vertices[i].nx = normals_xyz[i * 3 + 0];
      rec.cpu_vertices[i].ny = normals_xyz[i * 3 + 1];
      rec.cpu_vertices[i].nz = normals_xyz[i * 3 + 2];
    }
  }
  if (!normals_xyz) {
    compute_flat_or_smooth_normals(rec.cpu_vertices, rec.cpu_indices);
  }
  rec.dirty_upload = true;
  if (rec.blas.handle != VK_NULL_HANDLE && rec.dynamic) {
    rec.dirty_refit = true;
  } else {
    rec.dirty_rebuild = true;
  }
  instances_dirty_ = true;
  scene_revision_++;
}

void SceneManager::update_mesh_geometry(MeshId id,
                                        const float* positions_xyz,
                                        uint32_t vertex_count,
                                        const uint32_t* indices,
                                        uint32_t active_triangle_count,
                                        const float* normals_xyz,
                                        bool topology_changed) {
  if (!id.valid() || id.slot() >= meshes_.size()) {
    throw std::invalid_argument("update_mesh_geometry: invalid MeshId.");
  }
  auto& rec = meshes_[id.slot()];
  if (!rec.alive || rec.generation != id.generation()) {
    throw std::invalid_argument("update_mesh_geometry: stale MeshId.");
  }
  if (!positions_xyz || !indices || vertex_count == 0 || active_triangle_count == 0) {
    throw std::invalid_argument("update_mesh_geometry: requires non-empty geometry.");
  }
  if (active_triangle_count > (UINT32_MAX / 3u)) {
    throw std::invalid_argument("update_mesh_geometry: active_triangle_count overflow.");
  }
  const uint32_t idx_count = active_triangle_count * 3u;

  // Build & validate new buffers BEFORE mutating mesh state (Codex M1 #4)
  std::vector<GpuVertex> new_verts(vertex_count);
  for (uint32_t i = 0; i < vertex_count; ++i) {
    new_verts[i].px = positions_xyz[i * 3 + 0];
    new_verts[i].py = positions_xyz[i * 3 + 1];
    new_verts[i].pz = positions_xyz[i * 3 + 2];
    new_verts[i].u = 0.0f;
    new_verts[i].v = 0.0f;
    if (normals_xyz) {
      new_verts[i].nx = normals_xyz[i * 3 + 0];
      new_verts[i].ny = normals_xyz[i * 3 + 1];
      new_verts[i].nz = normals_xyz[i * 3 + 2];
    } else {
      new_verts[i].nx = 0.0f;
      new_verts[i].ny = 1.0f;
      new_verts[i].nz = 0.0f;
    }
  }
  std::vector<uint32_t> new_indices(indices, indices + idx_count);
  validate_mesh_geometry_data(new_verts, new_indices, active_triangle_count);
  if (!normals_xyz) {
    compute_flat_or_smooth_normals(new_verts, new_indices);
  }

  const bool count_changed = (vertex_count != rec.cpu_vertices.size()) ||
                             (active_triangle_count != rec.active_triangle_count);
  const bool invalidate_topology = topology_changed || count_changed;

  if (invalidate_topology) {
    rec.cpu_prev_vertices.clear();
    rec.has_prev_verts = false;
    rec.topology_revision++;
  } else {
    rec.cpu_prev_vertices = rec.cpu_vertices;
    rec.has_prev_verts = true;
  }
  rec.vertex_revision++;
  rec.cpu_vertices = std::move(new_verts);
  rec.cpu_indices = std::move(new_indices);
  rec.active_triangle_count = active_triangle_count;

  rec.dirty_upload = true;
  rec.dirty_rebuild = true;  // D1/T2 water always rebuilds BLAS with exact active_triangle_count
  rec.dirty_refit = false;
  instances_dirty_ = true;
  scene_revision_++;
}

void SceneManager::remove_mesh(MeshId id) {
  if (!id.valid() || id.slot() >= meshes_.size()) return;
  auto& rec = meshes_[id.slot()];
  if (!rec.alive || rec.generation != id.generation()) return;
  rec.alive = false;
  rec.generation++;
  rec.cpu_vertices.clear();
  rec.cpu_prev_vertices.clear();
  rec.cpu_indices.clear();
  retire_buffer(std::move(rec.vertex_buf), UINT64_MAX);
  retire_buffer(std::move(rec.prev_vertex_buf), UINT64_MAX);
  retire_buffer(std::move(rec.index_buf), UINT64_MAX);
  retire_accel(rec.blas, UINT64_MAX);
  instances_dirty_ = true;
  scene_revision_++;
}

std::vector<MeshId> SceneManager::load_glb(const std::string& path) {
  tinygltf::Model model;
  tinygltf::TinyGLTF loader;
  std::string err, warn;
  bool ok = false;
  if (path.size() >= 4 && path.substr(path.size() - 4) == ".glb") {
    ok = loader.LoadBinaryFromFile(&model, &err, &warn, path);
  } else {
    ok = loader.LoadASCIIFromFile(&model, &err, &warn, path);
  }
  if (!ok) {
    throw std::runtime_error("load_glb failed for '" + path + "': " + err);
  }

  // Exception-safe rollback tracking for partial GLB imports (Codex M1 #17)
  std::vector<TextureId> created_textures;
  std::vector<MaterialId> created_materials;
  std::vector<MeshId> out_meshes;

  try {
    // Cache role-specific (image_idx, is_srgb) texture views so color & data roles never collide (Codex M1 #27)
    std::unordered_map<uint64_t, TextureId> img_tex_cache;
    auto resolve_tex = [&](int tex_idx, bool srgb) -> TextureId {
      if (tex_idx < 0 || tex_idx >= static_cast<int>(model.textures.size())) return {};
      int src = model.textures[tex_idx].source;
      if (src < 0 || src >= static_cast<int>(model.images.size())) return {};
      uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(src)) << 1) | (srgb ? 1ull : 0ull);
      if (auto it = img_tex_cache.find(key); it != img_tex_cache.end()) return it->second;
      const auto& img = model.images[src];
      if (img.image.empty() || img.width <= 0 || img.height <= 0 || img.component <= 0) return {};
      TextureId tid = create_texture(
          img.image.data(), static_cast<uint32_t>(img.width), static_cast<uint32_t>(img.height),
          static_cast<uint32_t>(img.component), srgb);
      created_textures.push_back(tid);
      img_tex_cache[key] = tid;
      return tid;
    };

    auto parse_uv_xform = [](const tinygltf::ExtensionMap& exts, TextureTransform& out) {
      auto it = exts.find("KHR_texture_transform");
      if (it == exts.end() || !it->second.IsObject()) return;
      const auto& obj = it->second;
      if (obj.Has("offset") && obj.Get("offset").ArrayLen() >= 2) {
        out.offset[0] = static_cast<float>(obj.Get("offset").Get(0).GetNumberAsDouble());
        out.offset[1] = static_cast<float>(obj.Get("offset").Get(1).GetNumberAsDouble());
      }
      if (obj.Has("scale") && obj.Get("scale").ArrayLen() >= 2) {
        out.scale[0] = static_cast<float>(obj.Get("scale").Get(0).GetNumberAsDouble());
        out.scale[1] = static_cast<float>(obj.Get("scale").Get(1).GetNumberAsDouble());
      }
      if (obj.Has("rotation")) {
        out.rotation = static_cast<float>(obj.Get("rotation").GetNumberAsDouble());
      }
    };

    std::vector<MaterialId> loaded_materials;
    loaded_materials.reserve(model.materials.size());
    for (const auto& m : model.materials) {
      MaterialSpec spec;
      const auto& pbr = m.pbrMetallicRoughness;
      if (pbr.baseColorFactor.size() >= 4) {
        for (int c = 0; c < 4; ++c) spec.base_color[c] = static_cast<float>(pbr.baseColorFactor[c]);
      }
      spec.metallic = static_cast<float>(pbr.metallicFactor);
      spec.roughness = static_cast<float>(pbr.roughnessFactor);
      if (m.emissiveFactor.size() >= 3) {
        for (int c = 0; c < 3; ++c) spec.emissive[c] = static_cast<float>(m.emissiveFactor[c]);
      }
      spec.normal_scale = static_cast<float>(m.normalTexture.scale);
      spec.occlusion_strength = static_cast<float>(m.occlusionTexture.strength);
      spec.double_sided = m.doubleSided;
      spec.alpha_cutoff = static_cast<float>(m.alphaCutoff);
      if (m.alphaMode == "MASK") spec.alpha_mode = AlphaMode::Mask;
      else if (m.alphaMode == "BLEND") spec.alpha_mode = AlphaMode::Blend;
      else spec.alpha_mode = AlphaMode::Opaque;

      spec.base_color_texture = resolve_tex(pbr.baseColorTexture.index, /*srgb=*/true);
      spec.metallic_roughness_texture = resolve_tex(pbr.metallicRoughnessTexture.index, /*srgb=*/false);
      spec.normal_texture = resolve_tex(m.normalTexture.index, /*srgb=*/false);
      spec.emissive_texture = resolve_tex(m.emissiveTexture.index, /*srgb=*/true);
      spec.occlusion_texture = resolve_tex(m.occlusionTexture.index, /*srgb=*/false);

      parse_uv_xform(pbr.baseColorTexture.extensions, spec.uv_transform);

      // KHR_materials_emissive_strength
      if (auto it = m.extensions.find("KHR_materials_emissive_strength"); it != m.extensions.end()) {
        if (it->second.Has("emissiveStrength")) {
          float es = static_cast<float>(it->second.Get("emissiveStrength").GetNumberAsDouble());
          for (int c = 0; c < 3; ++c) spec.emissive[c] *= es;
        }
      }
      // KHR_materials_ior
      if (auto it = m.extensions.find("KHR_materials_ior"); it != m.extensions.end()) {
        if (it->second.Has("ior")) {
          spec.ior = static_cast<float>(it->second.Get("ior").GetNumberAsDouble());
        }
      }
      // KHR_materials_transmission
      if (auto it = m.extensions.find("KHR_materials_transmission"); it != m.extensions.end()) {
        if (it->second.Has("transmissionFactor")) {
          spec.transmission = static_cast<float>(it->second.Get("transmissionFactor").GetNumberAsDouble());
        }
        if (it->second.Has("transmissionTexture") && it->second.Get("transmissionTexture").Has("index")) {
          spec.transmission_texture =
              resolve_tex(it->second.Get("transmissionTexture").Get("index").GetNumberAsInt(), /*srgb=*/false);
        }
      }
      // KHR_materials_volume
      if (auto it = m.extensions.find("KHR_materials_volume"); it != m.extensions.end()) {
        if (it->second.Has("attenuationDistance")) {
          spec.attenuation_distance = static_cast<float>(it->second.Get("attenuationDistance").GetNumberAsDouble());
        }
        if (it->second.Has("attenuationColor") && it->second.Get("attenuationColor").ArrayLen() >= 3) {
          for (int c = 0; c < 3; ++c) {
            spec.attenuation_color[c] = static_cast<float>(it->second.Get("attenuationColor").Get(c).GetNumberAsDouble());
          }
        }
      }
      // KHR_materials_specular
      if (auto it = m.extensions.find("KHR_materials_specular"); it != m.extensions.end()) {
        if (it->second.Has("specularFactor")) {
          spec.specular_factor = static_cast<float>(it->second.Get("specularFactor").GetNumberAsDouble());
        }
        if (it->second.Has("specularColorFactor") && it->second.Get("specularColorFactor").ArrayLen() >= 3) {
          for (int c = 0; c < 3; ++c) {
            spec.specular_color[c] = static_cast<float>(it->second.Get("specularColorFactor").Get(c).GetNumberAsDouble());
          }
        }
      }
      // KHR_materials_clearcoat
      if (auto it = m.extensions.find("KHR_materials_clearcoat"); it != m.extensions.end()) {
        if (it->second.Has("clearcoatFactor")) {
          spec.clearcoat_factor = static_cast<float>(it->second.Get("clearcoatFactor").GetNumberAsDouble());
        }
        if (it->second.Has("clearcoatRoughnessFactor")) {
          spec.clearcoat_roughness = static_cast<float>(it->second.Get("clearcoatRoughnessFactor").GetNumberAsDouble());
        }
        if (it->second.Has("clearcoatTexture") && it->second.Get("clearcoatTexture").Has("index")) {
          spec.clearcoat_texture =
              resolve_tex(it->second.Get("clearcoatTexture").Get("index").GetNumberAsInt(), /*srgb=*/false);
        }
        if (it->second.Has("clearcoatRoughnessTexture") && it->second.Get("clearcoatRoughnessTexture").Has("index")) {
          spec.clearcoat_roughness_texture =
              resolve_tex(it->second.Get("clearcoatRoughnessTexture").Get("index").GetNumberAsInt(), /*srgb=*/false);
        }
      }
      // Per-material bounce budget extension (primary name + legacy compatibility alias)
      for (const char* ext_name : {"SIMOPTICA_materials_pathtracing", "VIBOT_materials_pathtracing"}) {
        if (auto it = m.extensions.find(ext_name); it != m.extensions.end()) {
          if (it->second.Has("maxBounces")) {
            int mb = it->second.Get("maxBounces").GetNumberAsInt();
            if (mb >= 1) spec.max_surface_index = static_cast<uint32_t>(mb);
          }
          break;
        }
      }

      MaterialId mid = create_material(spec);
      created_materials.push_back(mid);
      loaded_materials.push_back(mid);
    }

    MaterialId default_gltf_mat{};
    auto get_default_material = [&]() -> MaterialId {
      if (!default_gltf_mat.valid()) {
        // glTF 2.0 specification default PBR metallic-roughness material.
        MaterialSpec gltf_default{};
        gltf_default.base_color = {1.0f, 1.0f, 1.0f, 1.0f};
        gltf_default.metallic = 1.0f;
        gltf_default.roughness = 1.0f;
        default_gltf_mat = create_material(gltf_default);
        created_materials.push_back(default_gltf_mat);
      }
      return default_gltf_mat;
    };

    auto node_local_matrix = [](const tinygltf::Node& node) -> glm::mat4 {
      if (node.matrix.size() == 16) {
        glm::mat4 m;
        for (int i = 0; i < 16; ++i) glm::value_ptr(m)[i] = static_cast<float>(node.matrix[i]);
        return m;
      }
      glm::vec3 t(0.0f);
      if (node.translation.size() == 3) {
        t = glm::vec3(static_cast<float>(node.translation[0]),
                      static_cast<float>(node.translation[1]),
                      static_cast<float>(node.translation[2]));
      }
      glm::quat q(1.0f, 0.0f, 0.0f, 0.0f);
      if (node.rotation.size() == 4) {
        q = glm::quat(static_cast<float>(node.rotation[3]),
                      static_cast<float>(node.rotation[0]),
                      static_cast<float>(node.rotation[1]),
                      static_cast<float>(node.rotation[2]));
      }
      glm::vec3 s(1.0f);
      if (node.scale.size() == 3) {
        s = glm::vec3(static_cast<float>(node.scale[0]),
                      static_cast<float>(node.scale[1]),
                      static_cast<float>(node.scale[2]));
      }
      return glm::translate(glm::mat4(1.0f), t) * glm::mat4_cast(q) * glm::scale(glm::mat4(1.0f), s);
    };

    auto emit_mesh = [&](int mesh_idx, const glm::mat4& xform) {
      if (mesh_idx < 0 || mesh_idx >= static_cast<int>(model.meshes.size())) return;
      const auto& gm = model.meshes[mesh_idx];
      const glm::mat3 m3 = glm::mat3(xform);
      const float det_m3 = glm::determinant(m3);
      const glm::mat3 nmat =
          (std::abs(det_m3) > 1e-12f) ? glm::inverseTranspose(m3) : glm::mat3(1.0f);

      for (const auto& prim : gm.primitives) {
        if (prim.mode != TINYGLTF_MODE_TRIANGLES && prim.mode != -1) continue;
        auto pos_it = prim.attributes.find("POSITION");
        if (pos_it == prim.attributes.end()) continue;

        std::vector<float> pos_f = decode_gltf_accessor_floats(model, pos_it->second, 3);
        const size_t vcount = pos_f.size() / 3u;
        if (vcount == 0) continue;

        std::vector<float> nrm_f;
        bool has_nrm = false;
        if (auto it = prim.attributes.find("NORMAL"); it != prim.attributes.end()) {
          nrm_f = decode_gltf_accessor_floats(model, it->second, 3);
          if (nrm_f.size() != vcount * 3u) {
            throw std::runtime_error("glTF: NORMAL count mismatches POSITION count.");
          }
          has_nrm = true;
        }

        std::vector<float> uv_f;
        bool has_uv = false;
        if (auto it = prim.attributes.find("TEXCOORD_0"); it != prim.attributes.end()) {
          uv_f = decode_gltf_accessor_floats(model, it->second, 2);
          if (uv_f.size() != vcount * 2u) {
            throw std::runtime_error("glTF: TEXCOORD_0 count mismatches POSITION count.");
          }
          has_uv = true;
        }

        std::vector<GpuVertex> verts(vcount);
        for (size_t i = 0; i < vcount; ++i) {
          glm::vec3 wp = glm::vec3(xform * glm::vec4(pos_f[i * 3 + 0], pos_f[i * 3 + 1], pos_f[i * 3 + 2], 1.0f));
          verts[i].px = wp.x;
          verts[i].py = wp.y;
          verts[i].pz = wp.z;
          if (has_nrm) {
            glm::vec3 wn = nmat * glm::vec3(nrm_f[i * 3 + 0], nrm_f[i * 3 + 1], nrm_f[i * 3 + 2]);
            float len = glm::length(wn);
            wn = (len > 1e-8f) ? (wn / len) : glm::vec3(0.0f, 1.0f, 0.0f);
            verts[i].nx = wn.x;
            verts[i].ny = wn.y;
            verts[i].nz = wn.z;
          } else {
            // glTF 2.0 sec 3.7.2.1: absent NORMAL attribute requires flat geometric normals
            verts[i].nx = 0.0f;
            verts[i].ny = 0.0f;
            verts[i].nz = 0.0f;
          }
          if (has_uv) {
            verts[i].u = uv_f[i * 2 + 0];
            verts[i].v = uv_f[i * 2 + 1];
          } else {
            verts[i].u = 0.0f;
            verts[i].v = 0.0f;
          }
        }

        std::vector<uint32_t> indices;
        if (prim.indices >= 0) {
          indices = decode_gltf_indices(model, prim.indices);
        } else {
          indices.resize(vcount);
          for (size_t i = 0; i < vcount; ++i) indices[i] = static_cast<uint32_t>(i);
        }

        if (indices.size() < 3 || (indices.size() % 3) != 0) continue;
        // Preserve outward geometric winding under negative-determinant mirrored glTF node transforms.
        if (det_m3 < 0.0f) {
          for (size_t i = 0; i + 2 < indices.size(); i += 3) {
            std::swap(indices[i + 1], indices[i + 2]);
          }
        }
        if (!has_nrm) {
          generate_missing_normals(verts, indices, missing_normal_mode_, missing_normal_crease_deg_);
        }
        MaterialId mid = (prim.material >= 0 && prim.material < static_cast<int>(loaded_materials.size()))
                             ? loaded_materials[prim.material]
                             : get_default_material();
        out_meshes.push_back(add_mesh(verts, indices, mid, /*dynamic=*/false));
      }
    };

    std::function<void(int, const glm::mat4&)> visit = [&](int node_idx, const glm::mat4& parent) {
      if (node_idx < 0 || node_idx >= static_cast<int>(model.nodes.size())) return;
      const auto& node = model.nodes[node_idx];
      glm::mat4 world = parent * node_local_matrix(node);
      if (node.mesh >= 0) {
        emit_mesh(node.mesh, world);
      }
      for (int child : node.children) {
        visit(child, world);
      }
    };

    if (!model.scenes.empty()) {
      int sidx = (model.defaultScene >= 0) ? model.defaultScene : 0;
      for (int root : model.scenes[sidx].nodes) {
        visit(root, glm::mat4(1.0f));
      }
    } else {
      for (size_t i = 0; i < model.meshes.size(); ++i) {
        emit_mesh(static_cast<int>(i), glm::mat4(1.0f));
      }
    }
    return out_meshes;
  } catch (...) {
    for (MeshId mid : out_meshes) remove_mesh(mid);
    for (MaterialId mat_id : created_materials) destroy_material(mat_id);
    for (TextureId tid : created_textures) destroy_texture(tid);
    throw;
  }
}

// ---------------------------------------------------------------------------
// Instances
// ---------------------------------------------------------------------------
InstanceId SceneManager::add_instance(MeshId mesh_id,
                                      const std::array<float, 16>& model_col_major,
                                      bool visible) {
  if (!mesh_id.valid() || mesh_id.slot() >= meshes_.size() || !meshes_[mesh_id.slot()].alive ||
      meshes_[mesh_id.slot()].generation != mesh_id.generation()) {
    throw std::invalid_argument("add_instance: invalid MeshId.");
  }
  if (!is_valid_affine_invertible_mat4(model_col_major)) {
    throw std::invalid_argument("add_instance: transform must be finite, affine, and invertible.");
  }
  uint32_t slot = UINT32_MAX;
  for (uint32_t i = 0; i < instances_.size(); ++i) {
    if (!instances_[i].alive) {
      slot = i;
      break;
    }
  }
  if (slot == UINT32_MAX) {
    slot = static_cast<uint32_t>(instances_.size());
    instances_.emplace_back();
  }
  auto& rec = instances_[slot];
  rec.generation = ++next_generation_;
  rec.alive = true;
  rec.mesh_id = mesh_id;
  rec.model = model_col_major;
  rec.visible = visible;
  instances_dirty_ = true;
  scene_revision_++;
  return InstanceId::make(slot, rec.generation);
}

void SceneManager::set_instance_transforms(
    const std::vector<InstanceId>& handles,
    const std::vector<std::array<float, 16>>& matrices_col_major) {
  if (handles.size() != matrices_col_major.size()) {
    throw std::invalid_argument("set_instance_transforms: handles and matrices length mismatch.");
  }
  // Preflight validate ALL handles and finite matrices before mutating any instance (Spec 5)
  for (size_t i = 0; i < handles.size(); ++i) {
    InstanceId id = handles[i];
    if (!id.valid() || id.slot() >= instances_.size() || !instances_[id.slot()].alive ||
        instances_[id.slot()].generation != id.generation()) {
      throw std::invalid_argument("set_instance_transforms: invalid or stale InstanceId at index " +
                                  std::to_string(i));
    }
    if (!is_valid_affine_invertible_mat4(matrices_col_major[i])) {
      throw std::invalid_argument("set_instance_transforms: invalid/singular matrix at index " +
                                  std::to_string(i));
    }
  }
  for (size_t i = 0; i < handles.size(); ++i) {
    instances_[handles[i].slot()].model = matrices_col_major[i];
  }
  if (!handles.empty()) {
    instances_dirty_ = true;
    scene_revision_++;
  }
}

void SceneManager::set_instance_visible(InstanceId id, bool visible) {
  if (!id.valid() || id.slot() >= instances_.size() || !instances_[id.slot()].alive ||
      instances_[id.slot()].generation != id.generation()) {
    throw std::invalid_argument("set_instance_visible: invalid or stale InstanceId.");
  }
  if (instances_[id.slot()].visible != visible) {
    instances_[id.slot()].visible = visible;
    instances_dirty_ = true;
    scene_revision_++;
  }
}

void SceneManager::remove_instance(InstanceId id) {
  if (!id.valid() || id.slot() >= instances_.size()) return;
  auto& rec = instances_[id.slot()];
  if (!rec.alive || rec.generation != id.generation()) return;
  rec.alive = false;
  rec.generation++;
  instances_dirty_ = true;
  scene_revision_++;
}

void SceneManager::set_lights(const std::vector<LightSpec>& lights) {
  lights_ = lights;
  lights_dirty_ = true;
  scene_revision_++;
}

void SceneManager::set_environment(const EnvironmentSpec& env) {
  environment_ = env;
  scene_revision_++;
}

void SceneManager::set_tonemap(const TonemapSpec& tm) {
  tonemap_ = tm;
  scene_revision_++;
}

void SceneManager::clear_scene() {
  rt_->wait_idle();
  for (auto& slot : tlas_slots_) {
    slot.tlas.reset(*rt_);
    slot.instances_buf.reset();
    slot.as_size = 0;
    slot.last_use_timeline = 0;
  }
  for (auto& m : meshes_) m.blas.reset(*rt_);
  for (auto& r : retired_) {
    if (r.accel != VK_NULL_HANDLE) {
      rt_->vk().vkDestroyAccelerationStructureKHR(rt_->device(), r.accel, nullptr);
    }
  }
  retired_.clear();
  instances_.clear();
  meshes_.clear();
  materials_.clear();
  textures_.clear();
  lights_.clear();
  environment_ = {};
  tonemap_ = {};
  gpu_materials_cpu_.clear();
  gpu_lights_cpu_.clear();
  gpu_instances_cpu_.clear();
  active_instance_slots_.clear();
  material_slot_to_gpu_index_.clear();
  max_material_surface_index_ = 1;
  for (auto& info : bindless_infos_) {
    info = {default_sampler_, fallback_white_image_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  }
  materials_dirty_ = true;
  lights_dirty_ = true;
  instances_dirty_ = true;
  textures_dirty_ = true;
  scene_revision_++;
}

uint32_t SceneManager::max_material_surface_index() const {
  uint32_t msi = 1;
  for (const auto& m : materials_) {
    if (m.alive) {
      msi = std::max(msi, std::max(1u, m.spec.max_surface_index));
    }
  }
  return msi;
}

std::vector<SceneManager::InstanceMotionKey> SceneManager::current_instance_motion_keys() const {
  std::vector<InstanceMotionKey> out;
  out.reserve(active_instance_slots_.size());
  for (uint32_t inst_slot : active_instance_slots_) {
    const auto& inst = instances_[inst_slot];
    const auto& mesh = meshes_[inst.mesh_id.slot()];
    InstanceMotionKey k;
    k.instance_raw = InstanceId::make(inst_slot, inst.generation).value;
    k.mesh_slot = inst.mesh_id.slot();
    k.topology_revision = mesh.topology_revision;
    k.vertex_revision = mesh.vertex_revision;
    k.model = inst.model;
    k.has_prev_verts = mesh.has_prev_verts;
    out.push_back(k);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Pass 0: GPU Sync (Textures + Meshes/BLAS + Materials + Lights + TLAS)
// ---------------------------------------------------------------------------
void SceneManager::ensure_scratch_buffer(VkDeviceSize min_size, uint64_t tv) {
  VkDeviceSize aligned = (min_size + 255ull) & ~255ull;
  if (blas_scratch_buf_.valid() && blas_scratch_buf_.size() >= aligned) return;
  retire_buffer(std::move(blas_scratch_buf_), tv);
  blas_scratch_buf_ = rhi::Buffer(
      *rt_, std::max<VkDeviceSize>(aligned, 4 * 1024 * 1024),
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
}

void SceneManager::build_or_update_blas(
    VkCommandBuffer cmd, MeshRecord& mesh, bool rebuild, uint64_t tv) {
  const auto& vk = rt_->vk();

  VkAccelerationStructureGeometryTrianglesDataKHR tri{
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
  tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
  tri.vertexData.deviceAddress = mesh.vertex_buf.device_address();
  tri.vertexStride = sizeof(GpuVertex);
  tri.maxVertex = static_cast<uint32_t>(mesh.cpu_vertices.size()) - 1u;
  tri.indexType = VK_INDEX_TYPE_UINT32;
  tri.indexData.deviceAddress = mesh.index_buf.device_address();

  VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
  geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
  geom.geometry.triangles = tri;
  // Prevent duplicate any-hit invocations on non-opaque alpha/transmissive triangles.
  geom.flags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;

  VkBuildAccelerationStructureFlagsKHR flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
  if (mesh.dynamic) {
    flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
            VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
  }

  const bool do_update = (!rebuild) && (mesh.blas.handle != VK_NULL_HANDLE) && mesh.dynamic;

  VkAccelerationStructureBuildGeometryInfoKHR bgi{
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
  bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
  bgi.flags = flags;
  bgi.mode = do_update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                       : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
  bgi.geometryCount = 1;
  bgi.pGeometries = &geom;

  uint32_t prim_count = mesh.active_triangle_count;
  VkAccelerationStructureBuildSizesInfoKHR sizes{
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
  vk.vkGetAccelerationStructureBuildSizesKHR(
      rt_->device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &prim_count, &sizes);

  if (!do_update) {
    retire_accel(mesh.blas, tv);
    mesh.blas.buffer = rhi::Buffer(
        *rt_, sizes.accelerationStructureSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    VkAccelerationStructureCreateInfoKHR asci{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    asci.buffer = mesh.blas.buffer.handle();
    asci.size = sizes.accelerationStructureSize;
    asci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    SIMOPTICA_VK_CHECK(vk.vkCreateAccelerationStructureKHR(rt_->device(), &asci, nullptr, &mesh.blas.handle));

    VkAccelerationStructureDeviceAddressInfoKHR dai{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    dai.accelerationStructure = mesh.blas.handle;
    mesh.blas.device_address = vk.vkGetAccelerationStructureDeviceAddressKHR(rt_->device(), &dai);
  }

  VkDeviceSize scratch_req = do_update ? sizes.updateScratchSize : sizes.buildScratchSize;
  ensure_scratch_buffer(scratch_req + 256, tv);
  VkDeviceAddress scratch_addr = (blas_scratch_buf_.device_address() + 255ull) & ~255ull;

  bgi.srcAccelerationStructure = do_update ? mesh.blas.handle : VK_NULL_HANDLE;
  bgi.dstAccelerationStructure = mesh.blas.handle;
  bgi.scratchData.deviceAddress = scratch_addr;

  VkAccelerationStructureBuildRangeInfoKHR range{};
  range.primitiveCount = prim_count;
  const VkAccelerationStructureBuildRangeInfoKHR* p_range = &range;
  vk.vkCmdBuildAccelerationStructuresKHR(cmd, 1, &bgi, &p_range);

  // Serialize scratch reuse between sequential BLAS builds
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
  mb.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
  mb.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
  mb.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                     VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
  VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  dep.memoryBarrierCount = 1;
  dep.pMemoryBarriers = &mb;
  vk.vkCmdPipelineBarrier2(cmd, &dep);
}

SyncTransaction SceneManager::sync_to_gpu(VkCommandBuffer cmd, uint64_t next_timeline_value) {
  SyncTransaction tx{};
  tx.active = true;
  tx.prev_fallback_uploaded = fallback_uploaded_;
  tx.prev_materials_dirty = materials_dirty_;
  tx.prev_lights_dirty = lights_dirty_;
  tx.prev_instances_dirty = instances_dirty_;
  tx.prev_textures_dirty = textures_dirty_;
  auto& stats = tx.stats;
  const auto& vk = rt_->vk();

  // Stamp any retired resources created outside sync_to_gpu with this submission's timeline
  for (auto& r : retired_) {
    if (r.retire_timeline == UINT64_MAX) {
      r.retire_timeline = next_timeline_value;
    }
  }

  auto upload_buf_via_staging = [&](const void* data, VkDeviceSize sz, rhi::Buffer& dst) {
    rhi::Buffer staging(
        *rt_, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    std::memcpy(staging.mapped(), data, static_cast<size_t>(sz));
    staging.flush();
    VkBufferCopy2 region{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
    region.size = sz;
    VkCopyBufferInfo2 ci{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
    ci.srcBuffer = staging.handle();
    ci.dstBuffer = dst.handle();
    ci.regionCount = 1;
    ci.pRegions = &region;
    vk.vkCmdCopyBuffer2(cmd, &ci);
    retire_buffer(std::move(staging), next_timeline_value);
  };

  bool any_transfer = false;

  const VkPipelineStageFlags2 sampled_read_stages =
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      (rt_->has_ray_tracing_pipeline() ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0ull);

  // 1. Upload fallback 1x1 white texture once
  if (!fallback_uploaded_) {
    uint8_t white[4] = {255, 255, 255, 255};
    rhi::Buffer staging(
        *rt_, 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    std::memcpy(staging.mapped(), white, 4);
    staging.flush();
    fallback_white_image_.transition(
        cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkBufferImageCopy2 bic{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bic.imageExtent = {1, 1, 1};
    VkCopyBufferToImageInfo2 cti{VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2};
    cti.srcBuffer = staging.handle();
    cti.dstImage = fallback_white_image_.handle();
    cti.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    cti.regionCount = 1;
    cti.pRegions = &bic;
    vk.vkCmdCopyBufferToImage2(cmd, &cti);
    fallback_white_image_.transition(
        cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        sampled_read_stages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    retire_buffer(std::move(staging), next_timeline_value);
    fallback_uploaded_ = true;
    any_transfer = true;
  }

  // 2. Upload dirty textures & generate mipmap chains (keep pending_pixels until commit_sync)
  for (uint32_t ti = 0; ti < textures_.size(); ++ti) {
    auto& tex = textures_[ti];
    if (!tex.alive || !tex.dirty_upload || tex.pending_pixels.empty()) continue;
    tx.touched_textures.push_back({ti, tex.image.layout()});
    VkDeviceSize sz = static_cast<VkDeviceSize>(tex.pending_pixels.size());
    rhi::Buffer staging(
        *rt_, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    std::memcpy(staging.mapped(), tex.pending_pixels.data(), static_cast<size_t>(sz));
    staging.flush();

    const VkPipelineStageFlags2 prev_src_stage =
        (tex.image.layout() == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_PIPELINE_STAGE_2_NONE : sampled_read_stages;
    const VkAccessFlags2 prev_src_access =
        (tex.image.layout() == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_ACCESS_2_NONE
                                                          : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    const uint32_t mips = tex.image.mip_levels();
    tex.image.transition(
        cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        prev_src_stage, prev_src_access,
        VK_PIPELINE_STAGE_2_COPY_BIT | (mips > 1u ? VK_PIPELINE_STAGE_2_BLIT_BIT : 0ull),
        VK_ACCESS_2_TRANSFER_WRITE_BIT);

    VkBufferImageCopy2 bic{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bic.imageExtent = {tex.width, tex.height, 1};
    VkCopyBufferToImageInfo2 cti{VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2};
    cti.srcBuffer = staging.handle();
    cti.dstImage = tex.image.handle();
    cti.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    cti.regionCount = 1;
    cti.pRegions = &bic;
    vk.vkCmdCopyBufferToImage2(cmd, &cti);

    if (mips <= 1u) {
      tex.image.transition(
          cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
          sampled_read_stages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    } else {
      int32_t mip_w = static_cast<int32_t>(tex.width);
      int32_t mip_h = static_cast<int32_t>(tex.height);
      for (uint32_t m = 1u; m < mips; ++m) {
        VkImageMemoryBarrier2 to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        to_src.srcStageMask = (m == 1u) ? VK_PIPELINE_STAGE_2_COPY_BIT : VK_PIPELINE_STAGE_2_BLIT_BIT;
        to_src.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        to_src.dstStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
        to_src.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        to_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to_src.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_src.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_src.image = tex.image.handle();
        to_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 1u, 0u, 1u};
        VkDependencyInfo dep_src{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep_src.imageMemoryBarrierCount = 1;
        dep_src.pImageMemoryBarriers = &to_src;
        vk.vkCmdPipelineBarrier2(cmd, &dep_src);

        int32_t next_w = std::max(1, mip_w / 2);
        int32_t next_h = std::max(1, mip_h / 2);
        VkImageBlit2 region{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
        region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 0u, 1u};
        region.srcOffsets[0] = {0, 0, 0};
        region.srcOffsets[1] = {mip_w, mip_h, 1};
        region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0u, 1u};
        region.dstOffsets[0] = {0, 0, 0};
        region.dstOffsets[1] = {next_w, next_h, 1};

        VkBlitImageInfo2 blit{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
        blit.srcImage = tex.image.handle();
        blit.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        blit.dstImage = tex.image.handle();
        blit.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        blit.regionCount = 1;
        blit.pRegions = &region;
        blit.filter = VK_FILTER_LINEAR;
        vk.vkCmdBlitImage2(cmd, &blit);

        VkImageMemoryBarrier2 to_ro{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        to_ro.srcStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
        to_ro.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        to_ro.dstStageMask = sampled_read_stages;
        to_ro.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        to_ro.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_ro.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_ro.image = tex.image.handle();
        to_ro.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 1u, 0u, 1u};
        VkDependencyInfo dep_ro{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep_ro.imageMemoryBarrierCount = 1;
        dep_ro.pImageMemoryBarriers = &to_ro;
        vk.vkCmdPipelineBarrier2(cmd, &dep_ro);

        mip_w = next_w;
        mip_h = next_h;
      }
      VkImageMemoryBarrier2 last_ro{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
      last_ro.srcStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
      last_ro.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
      last_ro.dstStageMask = sampled_read_stages;
      last_ro.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
      last_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      last_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      last_ro.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      last_ro.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      last_ro.image = tex.image.handle();
      last_ro.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mips - 1u, 1u, 0u, 1u};
      VkDependencyInfo dep_last{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      dep_last.imageMemoryBarrierCount = 1;
      dep_last.pImageMemoryBarriers = &last_ro;
      vk.vkCmdPipelineBarrier2(cmd, &dep_last);
      tex.image.set_tracked_layout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    retire_buffer(std::move(staging), next_timeline_value);
    tex.dirty_upload = false;
    any_transfer = true;
  }

  // 3. Upload dirty mesh vertex/index buffers
  const VkBufferUsageFlags geom_usage =
      VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;

  bool any_blas_work = false;
  for (uint32_t mi = 0; mi < meshes_.size(); ++mi) {
    auto& mesh = meshes_[mi];
    if (!mesh.alive || !mesh.dirty_upload) continue;
    tx.touched_meshes.push_back({mi, mesh.dirty_upload, mesh.dirty_refit, mesh.dirty_rebuild});
    const uint32_t vcount = static_cast<uint32_t>(mesh.cpu_vertices.size());
    const uint32_t icount = static_cast<uint32_t>(mesh.cpu_indices.size());
    const VkDeviceSize vsize = static_cast<VkDeviceSize>(vcount) * sizeof(GpuVertex);
    const VkDeviceSize isize = static_cast<VkDeviceSize>(icount) * sizeof(uint32_t);

    if (!mesh.vertex_buf.valid() || vcount > mesh.gpu_vertex_capacity) {
      retire_buffer(std::move(mesh.vertex_buf), next_timeline_value);
      mesh.vertex_buf = rhi::Buffer(*rt_, vsize, geom_usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
      mesh.gpu_vertex_capacity = vcount;
      mesh.dirty_rebuild = true;
    }
    upload_buf_via_staging(mesh.cpu_vertices.data(), vsize, mesh.vertex_buf);

    if (mesh.has_prev_verts && mesh.cpu_prev_vertices.size() == vcount) {
      if (!mesh.prev_vertex_buf.valid() || mesh.prev_vertex_buf.size() < vsize) {
        retire_buffer(std::move(mesh.prev_vertex_buf), next_timeline_value);
        mesh.prev_vertex_buf = rhi::Buffer(
            *rt_, vsize,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
      }
      upload_buf_via_staging(mesh.cpu_prev_vertices.data(), vsize, mesh.prev_vertex_buf);
    }

    if (!mesh.index_buf.valid() || icount > mesh.gpu_index_capacity) {
      retire_buffer(std::move(mesh.index_buf), next_timeline_value);
      mesh.index_buf = rhi::Buffer(*rt_, isize, geom_usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
      mesh.gpu_index_capacity = icount;
      mesh.dirty_rebuild = true;
    }
    upload_buf_via_staging(mesh.cpu_indices.data(), isize, mesh.index_buf);

    mesh.dirty_upload = false;
    any_transfer = true;
    if (mesh.dirty_rebuild || mesh.dirty_refit) any_blas_work = true;
  }

  // 4. Pack & upload dirty materials
  if (materials_dirty_ || !material_ssbo_.valid()) {
    gpu_materials_cpu_.clear();
    material_slot_to_gpu_index_.clear();
    max_material_surface_index_ = 1;
    for (uint32_t i = 0; i < materials_.size(); ++i) {
      if (!materials_[i].alive) continue;
      const auto& s = materials_[i].spec;
      material_slot_to_gpu_index_[i] = static_cast<uint32_t>(gpu_materials_cpu_.size());
      GpuMaterial gm{};
      for (int c = 0; c < 4; ++c) gm.base_color[c] = s.base_color[c];
      for (int c = 0; c < 3; ++c) {
        gm.emissive[c] = s.emissive[c];
        gm.specular_color[c] = s.specular_color[c];
        gm.attenuation_color[c] = s.attenuation_color[c];
      }
      gm.roughness = std::clamp(s.roughness, 0.01f, 1.0f);
      gm.metallic = std::clamp(s.metallic, 0.0f, 1.0f);
      gm.ior = std::max(s.ior, 1.0f);
      gm.transmission = std::clamp(s.transmission, 0.0f, 1.0f);
      gm.alpha_cutoff = s.alpha_cutoff;
      gm.specular_factor = s.specular_factor;
      gm.attenuation_distance = std::max(s.attenuation_distance, 1e-4f);
      gm.clearcoat_factor = std::clamp(s.clearcoat_factor, 0.0f, 1.0f);
      gm.clearcoat_roughness = std::clamp(s.clearcoat_roughness, 0.01f, 1.0f);
      gm.normal_scale = s.normal_scale;
      gm.occlusion_strength = s.occlusion_strength;

      const uint32_t msi = std::max(1u, std::min(s.max_surface_index, 255u));
      max_material_surface_index_ = std::max(max_material_surface_index_, msi);
      gm.flags = (static_cast<uint32_t>(s.alpha_mode) & 0x3u) |
                 (s.double_sided ? (1u << 2) : 0u) |
                 ((msi & 0xFFu) << 8);

      gm.base_color_tex = resolve_texture_slot(s.base_color_texture);
      gm.normal_tex = resolve_texture_slot(s.normal_texture);
      gm.mr_tex = resolve_texture_slot(s.metallic_roughness_texture);
      gm.emissive_tex = resolve_texture_slot(s.emissive_texture);
      gm.transmission_tex = resolve_texture_slot(s.transmission_texture);
      gm.clearcoat_tex = resolve_texture_slot(s.clearcoat_texture);
      gm.clearcoat_rough_tex = resolve_texture_slot(s.clearcoat_roughness_texture);
      gm.occlusion_tex = resolve_texture_slot(s.occlusion_texture);

      // glTF 2.0 KHR_texture_transform: T * R * S where +rotation maps (1,0) -> (0,+1) (Codex M1 #22)
      float c = std::cos(s.uv_transform.rotation);
      float sn = std::sin(s.uv_transform.rotation);
      gm.uv_m00 = c * s.uv_transform.scale[0];
      gm.uv_m01 = -sn * s.uv_transform.scale[1];
      gm.uv_tx = s.uv_transform.offset[0];
      gm.uv_m10 = sn * s.uv_transform.scale[0];
      gm.uv_m11 = c * s.uv_transform.scale[1];
      gm.uv_ty = s.uv_transform.offset[1];
      gpu_materials_cpu_.push_back(gm);
    }
    if (gpu_materials_cpu_.empty()) {
      GpuMaterial dummy{};
      dummy.base_color[0] = dummy.base_color[1] = dummy.base_color[2] = 0.8f;
      dummy.base_color[3] = 1.0f;
      dummy.roughness = 0.5f;
      dummy.ior = 1.5f;
      dummy.specular_factor = 1.0f;
      dummy.specular_color[0] = dummy.specular_color[1] = dummy.specular_color[2] = 1.0f;
      dummy.base_color_tex = dummy.normal_tex = dummy.mr_tex = dummy.emissive_tex = -1;
      dummy.transmission_tex = dummy.clearcoat_tex = dummy.clearcoat_rough_tex = dummy.occlusion_tex = -1;
      dummy.uv_m00 = dummy.uv_m11 = 1.0f;
      gpu_materials_cpu_.push_back(dummy);
    }

    VkDeviceSize sz = gpu_materials_cpu_.size() * sizeof(GpuMaterial);
    if (!material_ssbo_.valid() || material_ssbo_.size() < sz) {
      retire_buffer(std::move(material_ssbo_), next_timeline_value);
      material_ssbo_ = rhi::Buffer(
          *rt_, sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    }
    upload_buf_via_staging(gpu_materials_cpu_.data(), sz, material_ssbo_);
    materials_dirty_ = false;
    instances_dirty_ = true;  // material indices may have compacted
    any_transfer = true;
  }

  // 5. Pack & upload dirty lights
  if (lights_dirty_ || !light_ssbo_.valid()) {
    gpu_lights_cpu_.clear();
    for (const auto& l : lights_) {
      if (!l.enabled || l.intensity <= 0.0f) continue;
      GpuLight gl{};
      for (int c = 0; c < 3; ++c) {
        gl.position[c] = l.position[c];
        gl.color[c] = l.color[c];
      }
      glm::vec3 dir = l.use_euler ? euler_deg_to_spot_dir(l.rotation_deg)
                                  : glm::vec3(l.direction[0], l.direction[1], l.direction[2]);
      float dlen = glm::length(dir);
      dir = (dlen > 1e-6f) ? (dir / dlen) : glm::vec3(0.0f, -1.0f, 0.0f);
      gl.direction[0] = dir.x;
      gl.direction[1] = dir.y;
      gl.direction[2] = dir.z;
      gl.type = static_cast<uint32_t>(l.type);
      gl.intensity = l.intensity;
      gl.radius = std::max(0.0f, l.radius);
      gl.range = std::max(0.0f, l.range);
      gl.cos_inner = std::cos(std::clamp(l.inner_cone_deg, 0.0f, 89.9f) * kDegToRad);
      gl.cos_outer = std::cos(std::clamp(std::max(l.outer_cone_deg, l.inner_cone_deg + 0.01f), 0.01f, 90.0f) * kDegToRad);
      gl.attenuation_mode = l.attenuation_mode;
      gpu_lights_cpu_.push_back(gl);
    }

    VkDeviceSize sz = std::max<size_t>(1, gpu_lights_cpu_.size()) * sizeof(GpuLight);
    if (!light_ssbo_.valid() || light_ssbo_.size() < sz) {
      retire_buffer(std::move(light_ssbo_), next_timeline_value);
      light_ssbo_ = rhi::Buffer(
          *rt_, sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    }
    if (!gpu_lights_cpu_.empty()) {
      upload_buf_via_staging(gpu_lights_cpu_.data(), gpu_lights_cpu_.size() * sizeof(GpuLight), light_ssbo_);
      any_transfer = true;
    }
    lights_dirty_ = false;
  }

  // Barrier: Transfer writes -> Accel build reads & shader reads (Compute + RT)
  if (any_transfer) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    if (rt_->has_ray_tracing_pipeline()) {
      mb.dstStageMask |= VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
    }
    mb.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                       VK_ACCESS_2_SHADER_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vk.vkCmdPipelineBarrier2(cmd, &dep);
  }

  // 6. Build or refit dirty BLASes
  for (uint32_t mi = 0; mi < meshes_.size(); ++mi) {
    auto& mesh = meshes_[mi];
    if (!mesh.alive) continue;
    if (mesh.dirty_rebuild) {
      tx.touched_meshes.push_back({mi, mesh.dirty_upload, mesh.dirty_refit, mesh.dirty_rebuild});
      build_or_update_blas(cmd, mesh, /*rebuild=*/true, next_timeline_value);
      mesh.dirty_rebuild = false;
      mesh.dirty_refit = false;
      stats.blas_builds++;
      if (mesh.dynamic) stats.dynamic_blas_builds++;
      instances_dirty_ = true;
      any_blas_work = true;
    } else if (mesh.dirty_refit) {
      tx.touched_meshes.push_back({mi, mesh.dirty_upload, mesh.dirty_refit, mesh.dirty_rebuild});
      build_or_update_blas(cmd, mesh, /*rebuild=*/false, next_timeline_value);
      mesh.dirty_refit = false;
      stats.blas_refits++;
      instances_dirty_ = true;
      any_blas_work = true;
    }
  }
  (void)any_blas_work;

  // 7. Pack & upload instances + build TLAS when dirty (or if TLAS doesn't exist yet)
  if (instances_dirty_ || tlas_slots_[active_tlas_slot_].tlas.handle == VK_NULL_HANDLE) {
    gpu_instances_cpu_.clear();
    active_instance_slots_.clear();
    std::vector<VkAccelerationStructureInstanceKHR> tlas_insts;

    for (uint32_t i = 0; i < instances_.size(); ++i) {
      const auto& inst = instances_[i];
      if (!inst.alive || !inst.visible) continue;
      if (inst.mesh_id.slot() >= meshes_.size()) continue;
      const auto& mesh = meshes_[inst.mesh_id.slot()];
      // Validate full generational handle (Codex M1 #6)
      if (!mesh.alive || mesh.generation != inst.mesh_id.generation() ||
          mesh.blas.handle == VK_NULL_HANDLE) {
        continue;
      }

      const uint32_t gpu_idx = static_cast<uint32_t>(gpu_instances_cpu_.size());
      GpuInstance gi{};
      std::memcpy(gi.model, inst.model.data(), sizeof(gi.model));
      glm::mat4 mm;
      std::memcpy(glm::value_ptr(mm), inst.model.data(), sizeof(gi.model));
      glm::mat3 inv_t = glm::inverseTranspose(glm::mat3(mm));
      for (int c = 0; c < 3; ++c) {
        gi.inv_trans_3x4[c * 4 + 0] = inv_t[c][0];
        gi.inv_trans_3x4[c * 4 + 1] = inv_t[c][1];
        gi.inv_trans_3x4[c * 4 + 2] = inv_t[c][2];
        gi.inv_trans_3x4[c * 4 + 3] = 0.0f;
      }
      gi.vertex_bda = mesh.vertex_buf.device_address();
      gi.prev_vertex_bda = mesh.has_prev_verts ? mesh.prev_vertex_buf.device_address() : 0ull;
      gi.index_bda = mesh.index_buf.device_address();
      // Validate full MaterialId generation (Codex M1 #6)
      uint32_t mat_gpu_idx = 0u;
      bool force_opaque = true;
      if (mesh.material_id.valid() && mesh.material_id.slot() < materials_.size() &&
          materials_[mesh.material_id.slot()].alive &&
          materials_[mesh.material_id.slot()].generation == mesh.material_id.generation()) {
        auto mit = material_slot_to_gpu_index_.find(mesh.material_id.slot());
        if (mit != material_slot_to_gpu_index_.end()) mat_gpu_idx = mit->second;
        const auto& ms = materials_[mesh.material_id.slot()].spec;
        force_opaque = (ms.alpha_mode == AlphaMode::Opaque) && (ms.transmission <= 0.001f);
      }
      gi.material_index = mat_gpu_idx;
      gi.mesh_slot = inst.mesh_id.slot();
      gi.triangle_count = mesh.active_triangle_count;
      gi.flags = 1u | (mesh.has_prev_verts ? 2u : 0u);
      gpu_instances_cpu_.push_back(gi);
      active_instance_slots_.push_back(i);

      VkAccelerationStructureInstanceKHR ti{};
      // VkTransformMatrixKHR is 3x4 row-major; inst.model is 4x4 column-major
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
          ti.transform.matrix[r][c] = inst.model[c * 4 + r];
        }
      }
      ti.instanceCustomIndex = gpu_idx & 0xFFFFFFu;
      ti.mask = 0xFF;
      ti.instanceShaderBindingTableRecordOffset = 0;
      ti.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR |
                 (force_opaque ? VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR
                               : VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR);
      ti.accelerationStructureReference = mesh.blas.device_address;
      tlas_insts.push_back(ti);
    }

    VkDeviceSize inst_ssbo_sz = std::max<size_t>(1, gpu_instances_cpu_.size()) * sizeof(GpuInstance);
    if (!instance_ssbo_.valid() || instance_ssbo_.size() < inst_ssbo_sz) {
      retire_buffer(std::move(instance_ssbo_), next_timeline_value);
      instance_ssbo_ = rhi::Buffer(
          *rt_, inst_ssbo_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    }
    if (!gpu_instances_cpu_.empty()) {
      upload_buf_via_staging(
          gpu_instances_cpu_.data(), gpu_instances_cpu_.size() * sizeof(GpuInstance), instance_ssbo_);
    }

    const uint32_t next_slot = (active_tlas_slot_ + 1u) & 1u;
    TlasSlot& slot = tlas_slots_[next_slot];
    const bool slot_idle = (slot.last_use_timeline <= last_completed_timeline_);

    VkDeviceSize tlas_inst_sz =
        std::max<size_t>(1, tlas_insts.size()) * sizeof(VkAccelerationStructureInstanceKHR);
    if (!slot_idle || !slot.instances_buf.valid() || slot.instances_buf.size() < tlas_inst_sz) {
      retire_buffer(std::move(slot.instances_buf), next_timeline_value);
      const VkDeviceSize alloc_sz = std::max<VkDeviceSize>(
          tlas_inst_sz, static_cast<VkDeviceSize>(tlas_inst_sz * 3u / 2u));
      slot.instances_buf = rhi::Buffer(
          *rt_, alloc_sz,
          VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
              VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
          VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    }
    if (!tlas_insts.empty()) {
      upload_buf_via_staging(tlas_insts.data(), tlas_inst_sz, slot.instances_buf);
    }

    // Barrier before TLAS build
    VkMemoryBarrier2 pre_tlas{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    pre_tlas.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT |
                            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    pre_tlas.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT |
                             VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    pre_tlas.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    pre_tlas.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                             VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
                             VK_ACCESS_2_SHADER_READ_BIT;
    VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    pre_dep.memoryBarrierCount = 1;
    pre_dep.pMemoryBarriers = &pre_tlas;
    vk.vkCmdPipelineBarrier2(cmd, &pre_dep);

    VkAccelerationStructureGeometryInstancesDataKHR inst_data{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    inst_data.arrayOfPointers = VK_FALSE;
    inst_data.data.deviceAddress = slot.instances_buf.device_address();

    VkAccelerationStructureGeometryKHR tlas_geom{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    tlas_geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tlas_geom.geometry.instances = inst_data;

    VkAccelerationStructureBuildGeometryInfoKHR tbgi{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    tbgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    tbgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    tbgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    tbgi.geometryCount = 1;
    tbgi.pGeometries = &tlas_geom;

    uint32_t inst_count = static_cast<uint32_t>(tlas_insts.size());
    VkAccelerationStructureBuildSizesInfoKHR tsizes{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vk.vkGetAccelerationStructureBuildSizesKHR(
        rt_->device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tbgi, &inst_count, &tsizes);

    if (!slot_idle || slot.tlas.handle == VK_NULL_HANDLE ||
        slot.as_size < tsizes.accelerationStructureSize) {
      retire_accel(slot.tlas, next_timeline_value);
      const VkDeviceSize alloc_as_sz = std::max<VkDeviceSize>(
          tsizes.accelerationStructureSize,
          static_cast<VkDeviceSize>(tsizes.accelerationStructureSize * 3u / 2u));
      slot.tlas.buffer = rhi::Buffer(
          *rt_, alloc_as_sz,
          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
              VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
          VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
      VkAccelerationStructureCreateInfoKHR tasci{
          VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
      tasci.buffer = slot.tlas.buffer.handle();
      tasci.size = alloc_as_sz;
      tasci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
      SIMOPTICA_VK_CHECK(
          vk.vkCreateAccelerationStructureKHR(rt_->device(), &tasci, nullptr, &slot.tlas.handle));

      VkAccelerationStructureDeviceAddressInfoKHR tdai{
          VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
      tdai.accelerationStructure = slot.tlas.handle;
      slot.tlas.device_address =
          vk.vkGetAccelerationStructureDeviceAddressKHR(rt_->device(), &tdai);
      slot.as_size = alloc_as_sz;
    }

    ensure_scratch_buffer(tsizes.buildScratchSize + 256, next_timeline_value);
    VkDeviceAddress tscratch = (blas_scratch_buf_.device_address() + 255ull) & ~255ull;
    tbgi.dstAccelerationStructure = slot.tlas.handle;
    tbgi.scratchData.deviceAddress = tscratch;

    VkAccelerationStructureBuildRangeInfoKHR trange{};
    trange.primitiveCount = inst_count;
    const VkAccelerationStructureBuildRangeInfoKHR* p_trange = &trange;
    vk.vkCmdBuildAccelerationStructuresKHR(cmd, 1, &tbgi, &p_trange);

    // Final barrier: TLAS + Instance SSBO -> Compute/RT Shader reads
    VkMemoryBarrier2 post_tlas{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    post_tlas.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                             VK_PIPELINE_STAGE_2_COPY_BIT;
    post_tlas.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
                              VK_ACCESS_2_TRANSFER_WRITE_BIT;
    post_tlas.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    if (rt_->has_ray_tracing_pipeline()) {
      post_tlas.dstStageMask |= VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
    }
    post_tlas.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                              VK_ACCESS_2_SHADER_READ_BIT;
    VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    post_dep.memoryBarrierCount = 1;
    post_dep.pMemoryBarriers = &post_tlas;
    vk.vkCmdPipelineBarrier2(cmd, &post_dep);

    active_tlas_slot_ = next_slot;
    slot.last_use_timeline = next_timeline_value;
    instances_dirty_ = false;
    stats.tlas_rebuilt = true;
  } else {
    tlas_slots_[active_tlas_slot_].last_use_timeline = next_timeline_value;
  }

  return tx;
}

void SceneManager::commit_sync(SyncTransaction& tx) noexcept {
  if (!tx.active) return;
  for (const auto& t : tx.touched_textures) {
    if (t.slot < textures_.size()) {
      textures_[t.slot].pending_pixels.clear();
    }
  }
  tx.active = false;
}

void SceneManager::abort_sync(SyncTransaction& tx) noexcept {
  if (!tx.active) return;
  fallback_uploaded_ = tx.prev_fallback_uploaded;
  if (!fallback_uploaded_) fallback_white_image_.set_tracked_layout(VK_IMAGE_LAYOUT_UNDEFINED);
  materials_dirty_ = materials_dirty_ || tx.prev_materials_dirty;
  lights_dirty_ = lights_dirty_ || tx.prev_lights_dirty;
  instances_dirty_ = true;  // force TLAS rebuild on next valid submission
  textures_dirty_ = textures_dirty_ || tx.prev_textures_dirty;
  for (const auto& t : tx.touched_textures) {
    if (t.slot < textures_.size()) {
      textures_[t.slot].image.set_tracked_layout(t.prev_layout);
      textures_[t.slot].dirty_upload = true;
    }
  }
  for (const auto& m : tx.touched_meshes) {
    if (m.slot < meshes_.size()) {
      meshes_[m.slot].dirty_upload = meshes_[m.slot].dirty_upload || m.prev_dirty_upload;
      meshes_[m.slot].dirty_rebuild = true;  // safe full rebuild since build command never executed
      meshes_[m.slot].dirty_refit = false;
    }
  }
  tx.active = false;
}

}  // namespace scene
}  // namespace simoptica
