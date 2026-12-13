// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <volk.h>

#include <array>
#include <cstdint>
#include <memory>

#include "simoptica/rhi/image.hpp"
#include "simoptica/types.hpp"

namespace simoptica::rhi {

class BackendRuntime;

struct DenoiserInputs {
  Image2D* color_hdr = nullptr;
  Image2D* output_hdr = nullptr;
  Image2D* diffuse_albedo = nullptr;
  Image2D* specular_albedo = nullptr;
  Image2D* normal_roughness = nullptr;
  Image2D* depth = nullptr;
  Image2D* motion_vectors = nullptr;
  Image2D* specular_hit_dist = nullptr;

  // Staged image layouts mutated during transactional recording and published only on commit.
  VkImageLayout* color_layout = nullptr;
  VkImageLayout* output_layout = nullptr;
  VkImageLayout* diffuse_layout = nullptr;
  VkImageLayout* specular_layout = nullptr;
  VkImageLayout* normal_rough_layout = nullptr;
  VkImageLayout* depth_layout = nullptr;
  VkImageLayout* motion_layout = nullptr;
  VkImageLayout* spec_hit_layout = nullptr;

  uint32_t width = 0;
  uint32_t height = 0;
  float jitter_x = 0.0f;
  float jitter_y = 0.0f;
  bool reset_history = false;
  bool use_hw_depth = false;
  std::array<float, 16> world_to_view = {
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
  };
  std::array<float, 16> view_to_clip = {
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
  };
};

class IDenoiser {
 public:
  virtual ~IDenoiser() = default;
  virtual DenoiserMode mode() const = 0;
  virtual bool is_active() const = 0;
  virtual void ensure_size(VkCommandBuffer cmd, uint32_t width, uint32_t height, bool use_hw_depth) = 0;
  virtual void evaluate(VkCommandBuffer cmd, DenoiserInputs& inputs) = 0;
  virtual void release() noexcept = 0;
};

class PassthroughDenoiser final : public IDenoiser {
 public:
  explicit PassthroughDenoiser(BackendRuntime& rt) : rt_(rt) {}
  DenoiserMode mode() const override { return DenoiserMode::Off; }
  bool is_active() const override { return false; }
  void ensure_size(VkCommandBuffer, uint32_t, uint32_t, bool) override {}
  void evaluate(VkCommandBuffer cmd, DenoiserInputs& inputs) override;
  void release() noexcept override {}

 private:
  BackendRuntime& rt_;
};

class DlssRrDenoiser final : public IDenoiser {
 public:
  explicit DlssRrDenoiser(BackendRuntime& rt);
  ~DlssRrDenoiser() noexcept override;

  DlssRrDenoiser(const DlssRrDenoiser&) = delete;
  DlssRrDenoiser& operator=(const DlssRrDenoiser&) = delete;

  DenoiserMode mode() const override { return DenoiserMode::DlssRayReconstruction; }
  bool is_active() const override;
  void ensure_size(VkCommandBuffer cmd, uint32_t width, uint32_t height, bool use_hw_depth) override;
  void evaluate(VkCommandBuffer cmd, DenoiserInputs& inputs) override;
  void release() noexcept override;

 private:
  struct Impl;
  BackendRuntime& rt_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace simoptica::rhi
