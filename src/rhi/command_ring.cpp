// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#include "simoptica/rhi/command_ring.hpp"

#include <stdexcept>

#include "simoptica/rhi/backend_runtime.hpp"
#include "simoptica/rhi/vk_check.hpp"

namespace simoptica::rhi {

CommandRing::CommandRing(BackendRuntime& rt, uint32_t slot_count, bool export_external_semaphore)
    : rt_(&rt), external_semaphore_(export_external_semaphore) {
  if (slot_count == 0) {
    throw std::invalid_argument("CommandRing requires slot_count >= 1");
  }

  try {
    VkSemaphoreTypeCreateInfo type_ci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    type_ci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type_ci.initialValue = 0;

    VkExportSemaphoreCreateInfo export_ci{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
    if (external_semaphore_) {
#ifdef _WIN32
      export_ci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
#else
      export_ci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif
      type_ci.pNext = &export_ci;
    }

    VkSemaphoreCreateInfo sem_ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    sem_ci.pNext = &type_ci;
    SIMOPTICA_VK_CHECK(rt_->vk().vkCreateSemaphore(rt_->device(), &sem_ci, nullptr, &timeline_sem_));

    slots_.resize(slot_count);
    for (uint32_t i = 0; i < slot_count; ++i) {
      VkCommandPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
      pool_ci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
      pool_ci.queueFamilyIndex = rt_->queue_family();
      SIMOPTICA_VK_CHECK(rt_->vk().vkCreateCommandPool(rt_->device(), &pool_ci, nullptr, &slots_[i].pool));

      VkCommandBufferAllocateInfo alloc_ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
      alloc_ci.commandPool = slots_[i].pool;
      alloc_ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      alloc_ci.commandBufferCount = 1;
      SIMOPTICA_VK_CHECK(rt_->vk().vkAllocateCommandBuffers(rt_->device(), &alloc_ci, &slots_[i].cmd));
    }
  } catch (...) {
    reset();
    throw;
  }
}

CommandRing::~CommandRing() noexcept { reset(); }

void CommandRing::reset() noexcept {
  if (!rt_) return;
  wait_all_noexcept();
  for (auto& s : slots_) {
    if (s.pool != VK_NULL_HANDLE) {
      rt_->vk().vkDestroyCommandPool(rt_->device(), s.pool, nullptr);
      s.pool = VK_NULL_HANDLE;
      s.cmd = VK_NULL_HANDLE;
    }
  }
  slots_.clear();
  if (timeline_sem_ != VK_NULL_HANDLE) {
    rt_->vk().vkDestroySemaphore(rt_->device(), timeline_sem_, nullptr);
    timeline_sem_ = VK_NULL_HANDLE;
  }
  rt_ = nullptr;
}

CommandRing::AcquiredSlot CommandRing::begin_slot() {
  const uint32_t idx = cursor_ % static_cast<uint32_t>(slots_.size());
  Slot& slot = slots_[idx];
  if (slot.pending_value > 0) {
    wait(slot.pending_value);
  }
  SIMOPTICA_VK_CHECK(rt_->vk().vkResetCommandPool(rt_->device(), slot.pool, 0));

  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  SIMOPTICA_VK_CHECK(rt_->vk().vkBeginCommandBuffer(slot.cmd, &bi));

  if (latest_submitted_ > 0) {
    // Explicit cross-submission memory/execution barrier for Vulkan SyncVal on reused scene/staging buffers
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    rt_->vk().vkCmdPipelineBarrier2(slot.cmd, &dep);
  }

  AcquiredSlot out;
  out.slot_index = idx;
  out.cmd = slot.cmd;
  out.next_timeline_value = latest_submitted_ + 1;
  return out;
}

void CommandRing::abort_slot(const AcquiredSlot& slot) noexcept {
  if (!rt_ || slot.slot_index >= slots_.size()) return;
  rt_->vk().vkResetCommandPool(rt_->device(), slots_[slot.slot_index].pool, 0);
}

uint64_t CommandRing::commit(const AcquiredSlot& slot) {
  SIMOPTICA_VK_CHECK(rt_->vk().vkEndCommandBuffer(slot.cmd));

  VkCommandBufferSubmitInfo cmd_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
  cmd_info.commandBuffer = slot.cmd;

  VkSemaphoreSubmitInfo sig_info{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
  sig_info.semaphore = timeline_sem_;
  sig_info.value = slot.next_timeline_value;
  sig_info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

  VkSemaphoreSubmitInfo wait_info{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
  VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  if (latest_submitted_ > 0) {
    // Establish strict Vulkan 1.3 inter-submission memory & execution dependency for SyncVal
    wait_info.semaphore = timeline_sem_;
    wait_info.value = latest_submitted_;
    wait_info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    submit.waitSemaphoreInfoCount = 1;
    submit.pWaitSemaphoreInfos = &wait_info;
  }
  submit.commandBufferInfoCount = 1;
  submit.pCommandBufferInfos = &cmd_info;
  submit.signalSemaphoreInfoCount = 1;
  submit.pSignalSemaphoreInfos = &sig_info;

  {
    std::lock_guard<std::mutex> lock(rt_->queue_mutex());
    SIMOPTICA_VK_CHECK(rt_->vk().vkQueueSubmit2(rt_->queue(), 1, &submit, VK_NULL_HANDLE));
  }

  slots_[slot.slot_index].pending_value = slot.next_timeline_value;
  latest_submitted_ = slot.next_timeline_value;
  cursor_ = (slot.slot_index + 1) % static_cast<uint32_t>(slots_.size());
  return latest_submitted_;
}

bool CommandRing::wait(uint64_t timeline_value, uint64_t timeout_ns) const {
  if (!rt_ || timeline_sem_ == VK_NULL_HANDLE || timeline_value == 0) {
    return true;
  }
  VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
  wi.semaphoreCount = 1;
  wi.pSemaphores = &timeline_sem_;
  wi.pValues = &timeline_value;
  VkResult res = rt_->vk().vkWaitSemaphores(rt_->device(), &wi, timeout_ns);
  if (res == VK_TIMEOUT) {
    return false;
  }
  SIMOPTICA_VK_CHECK(res);
  return true;
}

void CommandRing::wait_all() const {
  if (latest_submitted_ > 0) {
    wait(latest_submitted_, UINT64_MAX);
  }
}

void CommandRing::wait_all_noexcept() const noexcept {
  if (!rt_ || timeline_sem_ == VK_NULL_HANDLE || latest_submitted_ == 0) return;
  VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
  wi.semaphoreCount = 1;
  wi.pSemaphores = &timeline_sem_;
  wi.pValues = &latest_submitted_;
  rt_->vk().vkWaitSemaphores(rt_->device(), &wi, UINT64_MAX);
}

}  // namespace simoptica::rhi
