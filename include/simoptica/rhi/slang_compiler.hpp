// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace simoptica::rhi {

struct ShaderCompileRequest {
  std::string source_path;  // relative to shader_dir or absolute
  std::string entry_point;
  std::vector<std::pair<std::string, std::string>> defines;
  std::string shader_dir_override;  // optional per-session search directory
};

// Resident libslang compiler session with transitive-dependency-aware SPIR-V caching.
// Cache key binds Slang build tag + layout ABI + target/profile options + source & dependency hashes.
class SlangCompiler {
 public:
  static constexpr uint32_t kLayoutAbiVersion = 1;

  explicit SlangCompiler(std::string default_shader_dir);
  ~SlangCompiler();

  SlangCompiler(const SlangCompiler&) = delete;
  SlangCompiler& operator=(const SlangCompiler&) = delete;

  std::vector<uint32_t> compile_spirv(const ShaderCompileRequest& req);
  const std::string& default_shader_dir() const { return default_shader_dir_; }
  std::string slang_version() const;

 private:
  struct Impl;
  struct CacheEntry {
    std::vector<uint32_t> spirv;
    std::vector<std::pair<std::string, uint64_t>> dep_hashes;
  };

  std::string default_shader_dir_;
  std::unique_ptr<Impl> impl_;
  std::mutex mutex_;
  std::unordered_map<std::string, CacheEntry> cache_;
};

}  // namespace simoptica::rhi
