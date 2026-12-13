// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <volk.h>

#include <cstdint>
#include <vector>

namespace simoptica::rhi {

class BackendRuntime;

class CommandRing {
 public:
  CommandRing() = default;
  CommandRing(BackendRuntime& rt, uint32_t slot_count = 2, bool export_external_semaphore = false);
  ~CommandRing() noexcept;

  CommandRing(const CommandRing&) = delete;
  CommandRing& operator=(const CommandRing&) = delete;

  void reset() noexcept;

  struct AcquiredSlot {
    uint32_t slot_index = 0;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint64_t next_timeline_value = 0;
  };

  AcquiredSlot begin_slot();
  void abort_slot(const AcquiredSlot& slot) noexcept;
  uint64_t commit(const AcquiredSlot& slot);
  bool wait(uint64_t timeline_value, uint64_t timeout_ns = UINT64_MAX) const;
  void wait_all() const;
  void wait_all_noexcept() const noexcept;

  VkSemaphore timeline_semaphore() const { return timeline_sem_; }
  uint64_t latest_submitted() const { return latest_submitted_; }
  bool has_external_semaphore() const { return external_semaphore_; }

 private:
  struct Slot {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint64_t pending_value = 0;
  };

  BackendRuntime* rt_ = nullptr;
  VkSemaphore timeline_sem_ = VK_NULL_HANDLE;
  std::vector<Slot> slots_;
  uint32_t cursor_ = 0;
  uint64_t latest_submitted_ = 0;
  bool external_semaphore_ = false;
};

}  // namespace simoptica::rhi
