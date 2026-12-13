// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#include "simoptica/rhi/slang_compiler.hpp"

#include <slang-com-ptr.h>
#include <slang.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace simoptica::rhi {

namespace {

uint64_t hash_file_fnv1a(const std::filesystem::path& p, std::string* out_text = nullptr) {
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("SlangCompiler: failed to open shader file: " + p.string());
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  std::string text = oss.str();
  uint64_t h = 14695981039346656037ull;
  for (unsigned char c : text) {
    h ^= static_cast<uint64_t>(c);
    h *= 1099511628211ull;
  }
  if (out_text) *out_text = std::move(text);
  return h;
}

}  // namespace

struct SlangCompiler::Impl {
  Slang::ComPtr<slang::IGlobalSession> global_session;
};

SlangCompiler::SlangCompiler(std::string default_shader_dir)
    : default_shader_dir_(std::move(default_shader_dir)), impl_(std::make_unique<Impl>()) {
  SlangResult res = slang::createGlobalSession(impl_->global_session.writeRef());
  if (SLANG_FAILED(res) || !impl_->global_session) {
    throw std::runtime_error("SlangCompiler: slang::createGlobalSession failed.");
  }
}

SlangCompiler::~SlangCompiler() = default;

std::string SlangCompiler::slang_version() const {
  if (impl_ && impl_->global_session) {
    const char* tag = impl_->global_session->getBuildTagString();
    if (tag && *tag) return std::string(tag);
  }
  return "unknown";
}

std::vector<uint32_t> SlangCompiler::compile_spirv(const ShaderCompileRequest& req) {
  std::lock_guard<std::mutex> lock(mutex_);

  const std::string& search_dir =
      req.shader_dir_override.empty() ? default_shader_dir_ : req.shader_dir_override;

  std::filesystem::path src_path(req.source_path);
  if (src_path.is_relative()) {
    src_path = std::filesystem::path(search_dir) / src_path;
  }
  std::string source_text;
  const uint64_t src_hash = hash_file_fnv1a(src_path, &source_text);

  // Cache key encodes Slang version + layout ABI + compile options + source hash + entry + defines
  std::ostringstream key_ss;
  key_ss << "slang=" << slang_version()
         << "|abi=" << kLayoutAbiVersion
         << "|target=spirv_1_5|direct=1|layout=col_major"
         << "|dir=" << search_dir
         << "|src=" << src_path.string()
         << "|hash=" << std::hex << src_hash
         << "|ep=" << req.entry_point;
  for (const auto& [k, v] : req.defines) {
    key_ss << "|D:" << k << "=" << v;
  }
  const std::string cache_key = key_ss.str();

  // Verify transitive dependencies are unchanged before accepting cached SPIR-V (Codex #19)
  if (auto it = cache_.find(cache_key); it != cache_.end()) {
    bool deps_valid = true;
    for (const auto& [dep_path, expected_hash] : it->second.dep_hashes) {
      try {
        if (hash_file_fnv1a(dep_path) != expected_hash) {
          deps_valid = false;
          break;
        }
      } catch (...) {
        deps_valid = false;
        break;
      }
    }
    if (deps_valid) {
      return it->second.spirv;
    }
    cache_.erase(it);
  }

  slang::TargetDesc target_desc{};
  target_desc.format = SLANG_SPIRV;
  target_desc.profile = impl_->global_session->findProfile("spirv_1_5");
  target_desc.flags = SLANG_TARGET_FLAG_GENERATE_SPIRV_DIRECTLY;

  const char* search_paths[1] = {search_dir.c_str()};
  std::vector<slang::PreprocessorMacroDesc> macros;
  macros.reserve(req.defines.size());
  for (const auto& [k, v] : req.defines) {
    macros.push_back(slang::PreprocessorMacroDesc{k.c_str(), v.c_str()});
  }

  slang::CompilerOptionEntry opt_entries[1]{};
  opt_entries[0].name = slang::CompilerOptionName::EmitSpirvDirectly;
  opt_entries[0].value.kind = slang::CompilerOptionValueKind::Int;
  opt_entries[0].value.intValue0 = 1;

  slang::SessionDesc session_desc{};
  session_desc.targets = &target_desc;
  session_desc.targetCount = 1;
  session_desc.searchPaths = search_paths;
  session_desc.searchPathCount = 1;
  session_desc.preprocessorMacros = macros.empty() ? nullptr : macros.data();
  session_desc.preprocessorMacroCount = static_cast<SlangInt>(macros.size());
  session_desc.defaultMatrixLayoutMode = SLANG_MATRIX_LAYOUT_COLUMN_MAJOR;
  session_desc.compilerOptionEntries = opt_entries;
  session_desc.compilerOptionEntryCount = 1;

  Slang::ComPtr<slang::ISession> session;
  if (SLANG_FAILED(impl_->global_session->createSession(session_desc, session.writeRef())) || !session) {
    throw std::runtime_error("SlangCompiler: failed to create Slang session.");
  }

  Slang::ComPtr<slang::IBlob> diagnostics;
  std::string module_name = src_path.stem().string();
  std::string full_path_str = src_path.string();
  slang::IModule* module = session->loadModuleFromSourceString(
      module_name.c_str(), full_path_str.c_str(), source_text.c_str(), diagnostics.writeRef());
  if (!module) {
    std::string diag = diagnostics ? static_cast<const char*>(diagnostics->getBufferPointer()) : "unknown error";
    throw std::runtime_error("SlangCompiler: failed to compile module " + full_path_str + ":\n" + diag);
  }

  // Record transitive dependency hashes reported by Slang
  std::vector<std::pair<std::string, uint64_t>> dep_hashes;
  const int32_t dep_count = module->getDependencyFileCount();
  for (int32_t i = 0; i < dep_count; ++i) {
    const char* dep_p = module->getDependencyFilePath(i);
    if (dep_p && *dep_p) {
      std::error_code ec;
      if (std::filesystem::is_regular_file(dep_p, ec)) {
        dep_hashes.emplace_back(dep_p, hash_file_fnv1a(dep_p));
      }
    }
  }

  Slang::ComPtr<slang::IEntryPoint> entry_point;
  SlangResult ep_res = module->findEntryPointByName(req.entry_point.c_str(), entry_point.writeRef());
  if (SLANG_FAILED(ep_res) || !entry_point) {
    throw std::runtime_error("SlangCompiler: entry point '" + req.entry_point + "' not found in " + full_path_str);
  }

  slang::IComponentType* components[2] = {module, entry_point.get()};
  Slang::ComPtr<slang::IComponentType> program;
  diagnostics.setNull();
  if (SLANG_FAILED(session->createCompositeComponentType(components, 2, program.writeRef(), diagnostics.writeRef())) ||
      !program) {
    std::string diag = diagnostics ? static_cast<const char*>(diagnostics->getBufferPointer()) : "unknown error";
    throw std::runtime_error("SlangCompiler: composite program creation failed:\n" + diag);
  }

  Slang::ComPtr<slang::IComponentType> linked;
  diagnostics.setNull();
  if (SLANG_FAILED(program->link(linked.writeRef(), diagnostics.writeRef())) || !linked) {
    std::string diag = diagnostics ? static_cast<const char*>(diagnostics->getBufferPointer()) : "unknown error";
    throw std::runtime_error("SlangCompiler: link failed:\n" + diag);
  }

  Slang::ComPtr<slang::IBlob> spirv_blob;
  diagnostics.setNull();
  if (SLANG_FAILED(linked->getEntryPointCode(0, 0, spirv_blob.writeRef(), diagnostics.writeRef())) || !spirv_blob) {
    std::string diag = diagnostics ? static_cast<const char*>(diagnostics->getBufferPointer()) : "unknown error";
    throw std::runtime_error("SlangCompiler: SPIR-V emission failed:\n" + diag);
  }

  const size_t byte_size = spirv_blob->getBufferSize();
  if (byte_size == 0 || (byte_size % 4) != 0) {
    throw std::runtime_error("SlangCompiler: invalid SPIR-V byte size: " + std::to_string(byte_size));
  }

  CacheEntry entry;
  entry.spirv.resize(byte_size / sizeof(uint32_t));
  std::memcpy(entry.spirv.data(), spirv_blob->getBufferPointer(), byte_size);
  entry.dep_hashes = std::move(dep_hashes);
  cache_.emplace(cache_key, entry);
  return entry.spirv;
}

}  // namespace simoptica::rhi
