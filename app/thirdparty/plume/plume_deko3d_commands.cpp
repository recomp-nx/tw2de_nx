//
// plume deko3d back end (tw2de, 2026-10-17): command lists, the queue and the swapchain (plume_deko3d.cpp has the
// device). docs/deko3d-renderer.md section 4 maps each plume call to deko3d.
//
#include "plume_deko3d.h"

#include <switch.h>

#include <algorithm>
#include <cassert>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

namespace plume {
    DkImageFormat toDkFormat(RenderFormat format);

    void deko3dLog(const char *fmt, ...); // plume_deko3d.cpp
#define logf deko3dLog

    static constexpr uint32_t alignUp(uint32_t v, uint32_t a) { return (v + a - 1) / a * a; }

    // tw2de (2026-10-27): why the GPU stopped, before deko3d aborts. A GPU fault (an address the GPU may not read,
    // work that ran too long) only puts the queue in an error state; deko3d's release build then aborts at the next
    // submission or flush with nothing but result 2359-0001 (crash of 2026-10-27, loading a map: Queue::flush from a
    // compute dispatch). Here the channel's error notification and info are read and logged first (deko3d.log is
    // flushed at each line), with what the faulting address is, and the abort is ours.
    // deko3d 0.5.0's Queue: its state at +16 (2: error), its NvGpuChannel at +0x18 (dkQueueIsInErrorState and
    // Queue::checkError, disassembled from the build of 2026-10-27).
    static const char *notificationName(uint32_t type) {
        switch (type) {
        case 8: return "FifoErrorIdleTimeout (work ran too long)";
        case 13: return "GrErrorSwNotify";
        case 24: return "GrSemaphoreTimeout (a semaphore wait ran too long)";
        case 25: return "GrIllegalNotify";
        case 31: return "FifoErrorMmuErrFlt (the GPU used an address with no memory behind it)";
        case 32: return "PbdmaError (bad command data)";
        case 43: return "ResetChannelVerifError";
        case 80: return "PbdmaPushbufferCrcMismatch";
        default: return "?";
        }
    }

    // tw2de (2026-10-27): the channel's report, logged once: the notification, the error info, what a fault's
    // address is in. 'rc': the kickoff's result when a kickoff failed (0 otherwise).
    static std::atomic<Deko3DDevice *> g_faultDevice{nullptr};

    static void reportChannel(NvGpuChannel *channel, const char *where, uint32_t rc) {
        static std::atomic<bool> reported{false};
        if (reported.exchange(true))
            return;
        NvNotification n{};
        NvError e{};
        const Result rn = channel->base.has_init ? nvGpuChannelGetErrorNotification(channel, &n) : Result(-1);
        const Result re = channel->base.has_init ? nvGpuChannelGetErrorInfo(channel, &e) : Result(-1);
        logf("  the channel held %u gpfifo entries not yet given to the GPU", channel->num_entries);
        logf("GPU FAULT (%s, kickoff result 0x%X): notification (0x%X): type %u = %s, info16 0x%X, status 0x%X, at "
             "%" PRIu64 "; error info (0x%X): type %u, info %08X %08X %08X %08X %08X %08X %08X %08X",
             where, rc, rn, n.info32, notificationName(n.info32), n.info16, n.status, n.timestamp, re, e.type,
             e.info[0], e.info[1], e.info[2], e.info[3], e.info[4], e.info[5], e.info[6], e.info[7]);
        if (rc && !n.status)
            logf("  the kickoff failed with no GPU error reported (0x%X: module %u, description %u%s)", rc, R_MODULE(rc),
                 R_DESCRIPTION(rc), rc == MAKERESULT(Module_LibnxNvidia, LibnxNvidiaError_Timeout) ? " = Timeout: the "
                 "driver gave up waiting" : "");
        // tw2de (2026-10-27): what the driver had to keep track of: the live GPU memory blocks (each its own nvmap
        // handle and mapping), the ones waiting to be freed, the submissions not yet finished.
        if (Deko3DDevice *device = g_faultDevice.load()) {
            size_t retired = 0;
            {
                std::lock_guard<std::mutex> lock(device->retireMutex);
                retired = device->retired.size();
            }
            size_t live = 0;
            {
                std::lock_guard<std::mutex> lock(device->guardMutex);
                live = device->guarded.size();
            }
            logf("  %zu live GPU memory blocks, %zu of them waiting for their frame to be freed; submissions %" PRIu64
                 " made, %" PRIu64 " known finished", live, retired, device->submitSerial.load(),
                 device->completedSerial.load());
            logf("  %s", device->blockCensus().c_str());
        }
        // A fault's address, among the info words: is it in a buffer the device still has?
        if (Deko3DDevice *device = g_faultDevice.load()) {
            for (int i = 0; i + 1 < 8; i++) {
                const DkGpuAddr address = (DkGpuAddr(e.info[i + 1]) << 32) | e.info[i];
                if (address < 0x100000ull || (address >> 40))
                    continue;
                DkGpuAddr base = 0;
                uint32_t size = 0;
                const uint8_t *cpu = nullptr;
                if (device->findBuffer(address, base, size, cpu))
                    logf("  info %d-%d: GPU address 0x%" PRIX64 " is inside a live buffer 0x%" PRIX64 " (%u bytes, +0x%"
                         PRIX64 ")", i, i + 1, address, base, size, address - base);
                else
                    logf("  info %d-%d: GPU address 0x%" PRIX64 " is in no live buffer (freed, an image, or not an "
                         "address)", i, i + 1, address);
            }
        }
        logf("GPU FAULT: the game cannot go on (the GPU queue is lost); stopping here");
        diagAbortWithResult(MAKERESULT(359, DkResult_Fail));
    }

    static void checkQueue(Deko3DDevice *device, const char *where, bool ask_channel = false) {
        // tw2de (2026-10-27): 'ask_channel': the channel's error notification read here too (an ioctl, once a
        // submission), not only deko3d's state.
        g_faultDevice.store(device, std::memory_order_relaxed);
        auto *channel = reinterpret_cast<NvGpuChannel *>(reinterpret_cast<uint8_t *>(device->queue) + 0x18);
        if (!dkQueueIsInErrorState(device->queue)) {
            if (!ask_channel)
                return;
            NvNotification n{};
            if (!channel->base.has_init || R_FAILED(nvGpuChannelGetErrorNotification(channel, &n)) || !n.status)
                return;
        }
        reportChannel(channel, where, 0);
    }
}  // namespace plume

// tw2de (2026-10-27): a kickoff that failed (sdk/src/ui/switch_perf.cpp's __wrap_nvGpuChannelKickoff calls this),
// reported at once. deko3d's flush turns its queue to "error" there and stops the game at its next flush, inside the
// same submission, so a check around deko3d's calls never ran (the crashes of 2026-10-27: flush entered with the queue
// already in error, from a compute dispatch's command memory refill).
extern "C" void RexSwitchGpuKickoffFailed(NvGpuChannel *channel, uint32_t rc) {
    plume::reportChannel(channel, "a kickoff failed", rc);
}

// tw2de (2026-10-27): each new try of a kickoff that timed out (switch_perf.cpp), logged: whether the GPU finished
// its last submission meanwhile (wait 0x0) or is stuck (wait 0xD5C, a timeout too).
extern "C" void RexSwitchGpuKickoffRetried(NvGpuChannel *channel, uint32_t attempt, uint32_t rc, uint32_t wait_rc,
                                           uint64_t waited_us) {
    static std::atomic<uint32_t> logged{0};
    if (logged.fetch_add(1) < 64)
        plume::logf("kickoff timed out (0xD5C), try %u after waiting %" PRIu64 " us for the GPU (wait 0x%X): %s (0x%X), "
                    "%u gpfifo entries", attempt, waited_us, wait_rc, R_SUCCEEDED(rc) ? "accepted" : "failed again", rc,
                    channel->num_entries);
}

namespace plume {
    // The push constants' UBO binding in every stage, and the address window's storage binding (tools/deko3d_glsl.py).
    static constexpr uint32_t PushUboSlot = 5;
    static constexpr uint32_t TexSizeUboSlot = 3;  // tw2de (2026-10-19, txq)
    static constexpr uint32_t AddressWindowSlot = 15;
    // TW2 (2026-11-13, the user's request): 2 MB, so a whole frame's list of up to 2048 draws (~0.5 KB of commands a
    // draw in the prologue) fits in its first block (tw2de_deko3d_kick_submit off: one list a frame). A list still
    // grows by more blocks past it (addMemory).
    static constexpr uint32_t CommandBlockSize = 2u << 20;
    static constexpr uint32_t TransientBlockSize = 256u << 10;
    static const DkStage GraphicsStages[3] = {DkStage_Vertex, DkStage_Geometry, DkStage_Fragment};
    // Debug builds: the first operations of each kind, logged (what the frame is made of).
    static std::atomic<uint32_t> g_traceClears{0}, g_traceCopies{0}, g_traceTargets{0};

    Deko3DWritten g_deko3dWritten;  // tw2de (2026-12-29)

    // ---- Deko3DCommandList

    static void addMemoryCallback(void *user, DkCmdBuf, size_t minimum) {
        static_cast<Deko3DCommandList *>(user)->addMemory(minimum);
    }

    Deko3DCommandList::Deko3DCommandList(Deko3DCommandQueue *queue) : queue(queue), device(queue->device) {
        DkCmdBufMaker m;
        dkCmdBufMakerDefaults(&m, device->dk);
        m.userData = this;
        m.cbAddMem = addMemoryCallback;
        cmd = dkCmdBufCreate(&m);
    }

    Deko3DCommandList::~Deko3DCommandList() {
        if (device->queue)
            dkQueueWaitIdle(device->queue);
        if (cmd)
            dkCmdBufDestroy(cmd);
        for (auto &m : memory)
            device->destroyBlock(m.first);
        for (auto &t : transient)
            device->destroyBlock(t.first);
    }

    void Deko3DCommandList::addMemory(size_t minimum) {
        const uint32_t want = alignUp(uint32_t(std::max<size_t>(minimum, CommandBlockSize)), DK_MEMBLOCK_ALIGNMENT);
        while (memoryUsed < memory.size() && memory[memoryUsed].second < want)
            memoryUsed++;
        if (memoryUsed == memory.size()) {
            DkMemBlock block = device->makeBlock(want, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, "command memory");
            if (!block) {
                // tw2de (2026-10-22): makeBlock fails softly now; a command list cannot go on without memory.
                logf("command memory: no %u KiB block; stopping", want >> 10);
                diagAbortWithResult(MAKERESULT(Module_Libnx, LibnxError_OutOfMemory));
            }
            memory.push_back({block, want});
            GetDeko3DStats().commandBytes += want;
        }
        dkCmdBufAddMemory(cmd, memory[memoryUsed].first, 0, memory[memoryUsed].second);
        memoryUsed++;
    }

    bool Deko3DCommandList::transientAlloc(uint32_t size, uint32_t alignment, void **cpu, DkGpuAddr *gpu) {
        if (size > TransientBlockSize)
            return false;
        for (;;) {
            if (transientBlock < transient.size()) {
                const uint32_t at = alignUp(transientUsed, alignment);
                if (at + size <= transient[transientBlock].second) {
                    *cpu = static_cast<uint8_t *>(dkMemBlockGetCpuAddr(transient[transientBlock].first)) + at;
                    *gpu = dkMemBlockGetGpuAddr(transient[transientBlock].first) + at;
                    transientUsed = at + size;
                    return true;
                }
                transientBlock++;
                transientUsed = 0;
                continue;
            }
            DkMemBlock block = device->makeBlock(TransientBlockSize, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, "transient data");
            if (!block)
                return false;  // tw2de (2026-10-22): no memory (makeBlock fails softly now)
            transient.push_back({block, TransientBlockSize});
        }
    }

    void Deko3DCommandList::begin() {
        // The application waited for this list's last submission (as Vulkan requires before a reset): its command and
        // transient memory is free again. dkCmdBufClear rewinds into the memory fed last, so the first block is fed
        // explicitly (SwitchWakerHD: deko3d 0.5.0's clear keeps the old position).
        dkCmdBufClear(cmd);
        pendingBarrier = false;  // tw2de (2026-10-19): nothing held over from the list before
        pendingBarrierMode = DkBarrier_None;
        pendingBarrierInvalidate = 0;
        copyRunFenced = false;  // tw2de (2026-10-30)
        memoryUsed = 0;
        addMemory(0);
        transientBlock = 0;
        transientUsed = 0;
        open = true;
        list = 0;

        graphicsPipeline = nullptr;
        computePipeline = nullptr;
        boundStateHash = 0;
        drawnPipeline = nullptr;  // tw2de (2026-12-29)
        nextRepeats = false;
        meshStream = {0, 0};
        boundShaders[0] = boundShaders[1] = boundShaders[2] = nullptr;
        std::fill(std::begin(boundGroups), std::end(boundGroups), 0);
        extraWriteMask = 0;
        graphicsLayout = computeLayout = nullptr;
        boundImageSet = boundSamplerSet = 0;
        boundImageCount = boundSamplerCount = 0;
        graphicsUboValid = graphicsSsboValid = 0;
        computeUboValid = computeSsboValid = 0;
        computeUboDirty = computeSsboDirty = true;
        computePushSize = 0;
        memset(uboBoundStages, 0, sizeof(uboBoundStages));
        memset(ssboBoundStages, 0, sizeof(ssboBoundStages));
        framebuffer = nullptr;
        viewportCount = scissorCount = 0;
        indexAddress = 0;
        boundIndexFormat = DkIdxFormat_Uint16;
        boundTexCount[0] = boundTexCount[1] = boundTexCount[2] = 0;
        sharedBase = 0;
        sharedSize = 0;
        sharedCpu = nullptr;
        sharedWords = nullptr;  // tw2de (2026-10-19)
        sharedWordsSize = 0;
        descriptorEpoch = 0;
        // NaN: the first setBlendConstant of the list always writes it.
        blendConstant[0] = blendConstant[1] = blendConstant[2] = blendConstant[3] = __builtin_nanf("");

        // The push constants' UBO, bound once for every graphics stage. The vertex fetch data's binding (15) is each
        // draw's own range (Deko3DBindFetchData).
        graphicsUbo[PushUboSlot] = {device->pushAddr, Deko3DDevice::PushSize};
        graphicsUboValid |= 1u << PushUboSlot;
        // tw2de (2026-10-19, GPU, txq): the texture size buffer, for the shaders whose usage has UBO bit 3.
        graphicsUbo[TexSizeUboSlot] = {device->texSizeAddr, Deko3DDevice::TexSizeSize};
        graphicsUboValid |= 1u << TexSizeUboSlot;
        boundImageSetObj = nullptr;
        texSizeValid = 0;
        // Whatever the GPU holds of descriptors and shader code from before is dropped.
        dkCmdBufBarrier(cmd, DkBarrier_None, DkInvalidateFlags_Descriptors | DkInvalidateFlags_Shader);
        descriptorEpoch = currentEpoch();
        if (Deko3DGetOptions().tiledCache) {  // TW2 (2026-11-12, Deko3DOptions::tiledCache)
            dkCmdBufTiledCacheOp(cmd, DkTiledCacheOp_Enable);
        }
    }

    // Descriptors written and shader code loaded so far, as one number (flushDescriptorInvalidate).
    uint64_t Deko3DCommandList::currentEpoch() const {
        return device->descriptorEpoch.load(std::memory_order_acquire) ^ (device->codeEpoch.load(std::memory_order_acquire) << 40);
    }

    void Deko3DCommandList::end() {
        flushBarriers();
        list = dkCmdBufFinishList(cmd);
        open = false;
        // tw2de (2026-10-19, render-thread proposal 13): this list's draws into the totals.
        Deko3DStats &st = GetDeko3DStats();
        st.draws.store(st.draws.load(std::memory_order_relaxed) + statDraws, std::memory_order_relaxed);
        st.windowDraws.store(st.windowDraws.load(std::memory_order_relaxed) + statWindowDraws, std::memory_order_relaxed);
        statDraws = statWindowDraws = 0;
    }

    void Deko3DCommandList::flushDescriptorInvalidate() {
        // Descriptors the CPU wrote since this list last invalidated, or shader code loaded since: the GPU's caches of
        // them are dropped before the next draw or dispatch.
        const uint64_t epoch = currentEpoch();
        if (epoch != descriptorEpoch) {
            flushBarriers();
            dkCmdBufBarrier(cmd, DkBarrier_None, DkInvalidateFlags_Descriptors | DkInvalidateFlags_Shader);
            descriptorEpoch = epoch;
        }
    }

    // tw2de (2026-11-12, diagnostic): Deko3DOptions::barrierDiag's counts.
    namespace {
        struct BarrierDiagKey {
            uintptr_t caller; uint32_t stages, layouts, buffers, mode, invalidate;
            bool operator<(const BarrierDiagKey &o) const {
                return std::tie(caller, stages, layouts, buffers, mode, invalidate) <
                       std::tie(o.caller, o.stages, o.layouts, o.buffers, o.mode, o.invalidate);
            }
        };
        std::mutex g_barrierDiagMutex;
        std::map<BarrierDiagKey, uint64_t> g_barrierDiag;
        uint64_t g_barrierDiagMerged = 0, g_barrierDiagEmptyMerged = 0;
    }

    std::string Deko3DBarrierDiagTake() {
        std::lock_guard<std::mutex> lock(g_barrierDiagMutex);
        std::vector<std::pair<uint64_t, BarrierDiagKey>> rows;
        for (const auto &[k, n] : g_barrierDiag)
            rows.emplace_back(n, k);
        std::sort(rows.begin(), rows.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        const uintptr_t base = reinterpret_cast<uintptr_t>(&Deko3DFlushToMemory);
        char line[256];
        std::snprintf(line, sizeof(line), "[barriers] %llu merged into a pending one (%llu of them with nothing of their own); by caller (+FlushToMemory):",
                      (unsigned long long)g_barrierDiagMerged, (unsigned long long)g_barrierDiagEmptyMerged);
        std::string out = line;
        for (const auto &[n, k] : rows) {
            const long long off = (long long)k.caller - (long long)base;
            std::snprintf(line, sizeof(line), "\n  %8llu  %c0x%llx stages %x layouts %x buffers %u -> mode %u inval %x",
                          (unsigned long long)n, off < 0 ? '-' : '+', (unsigned long long)(off < 0 ? -off : off), k.stages,
                          k.layouts, k.buffers, k.mode, k.invalidate);
            out += line;
        }
        g_barrierDiag.clear();
        g_barrierDiagMerged = g_barrierDiagEmptyMerged = 0;
        return out;
    }

    void Deko3DCommandList::barriers(RenderBarrierStages stages, const RenderBufferBarrier *bufferBarriers, uint32_t bufferBarriersCount, const RenderTextureBarrier *textureBarriers, uint32_t textureBarriersCount) {
        const uintptr_t diagCaller = reinterpret_cast<uintptr_t>(__builtin_return_address(0));
        // Image layouts do not exist in deko3d: a barrier is an ordering of the GPU's work and an invalidation of its
        // caches. Rendering and compute before sampling: Fragments / Primitives with the texture cache dropped
        // (SwitchWakerHD's choices); the copy engine involved: Full (it waits for the copy engine too).
        uint32_t invalidate = 0;
        DkBarrier mode = DkBarrier_None;
        bool copy = (stages & RenderBarrierStage::COPY) != 0;
        for (uint32_t i = 0; i < textureBarriersCount; i++) {
            switch (textureBarriers[i].layout) {
            case RenderTextureLayout::SHADER_READ:
            case RenderTextureLayout::DEPTH_READ:
            case RenderTextureLayout::GENERAL:
                invalidate |= DkInvalidateFlags_Image;
                mode = std::max(mode, DkBarrier_Fragments);
                break;
            case RenderTextureLayout::COPY_SOURCE:
            case RenderTextureLayout::COPY_DEST:
            case RenderTextureLayout::RESOLVE_SOURCE:
            case RenderTextureLayout::RESOLVE_DEST:
                copy = true;
                break;
            case RenderTextureLayout::PRESENT:
            case RenderTextureLayout::COLOR_WRITE:
            case RenderTextureLayout::DEPTH_WRITE:
                mode = std::max(mode, DkBarrier_Fragments);
                // tw2de (2026-10-19, Deko3DOptions::leanBarriers): written next, not read: no invalidation.
                if (!Deko3DGetOptions().leanBarriers)
                    invalidate |= DkInvalidateFlags_Image;
                break;
            default:
                mode = std::max(mode, DkBarrier_Fragments);
                invalidate |= DkInvalidateFlags_Image;
                break;
            }
        }
        if (bufferBarriersCount) {
            invalidate |= DkInvalidateFlags_Shader | DkInvalidateFlags_Image;
            mode = std::max(mode, DkBarrier_Primitives);
        }
        if (stages & RenderBarrierStage::COMPUTE)
            mode = std::max(mode, DkBarrier_Primitives);
        if (copy)
            mode = DkBarrier_Full;
        if (mode == DkBarrier_None && textureBarriersCount == 0 && bufferBarriersCount == 0)
            mode = DkBarrier_Primitives;
        if (Deko3DGetOptions().barrierDiag) {
            uint32_t layouts = 0;
            for (uint32_t i = 0; i < textureBarriersCount; i++)
                layouts |= 1u << (uint32_t(textureBarriers[i].layout) & 31u);
            std::lock_guard<std::mutex> lock(g_barrierDiagMutex);
            g_barrierDiag[{diagCaller, uint32_t(stages), layouts, bufferBarriersCount, uint32_t(mode), invalidate}]++;
            if (Deko3DGetOptions().mergeBarriers && pendingBarrier) {
                g_barrierDiagMerged++;
                if (textureBarriersCount == 0 && bufferBarriersCount == 0)
                    g_barrierDiagEmptyMerged++;
            }
        }
        if (Deko3DGetOptions().mergeBarriers) {
            // tw2de (2026-10-19): held until the next command that does work (flushBarriers), merged with any
            // barrier recorded before then.
            pendingBarrierMode = pendingBarrier ? std::max(pendingBarrierMode, mode) : mode;
            pendingBarrierInvalidate |= invalidate;
            pendingBarrier = true;
            return;
        }
        emitBarrier(mode, invalidate);
    }

    void Deko3DFlushToMemory(RenderCommandList *list) {
        if (g_deko3dWritten.list && list == g_deko3dWritten.list) {
            g_deko3dWritten.to->flushToMemory();
            return;
        }
        Deko3DCommandList *l = static_cast<Deko3DCommandList *>(list);
        if (!l)
            return;
        l->flushBarriers();
        dkCmdBufBarrier(l->cmd, DkBarrier_Full, DkInvalidateFlags_L2Cache);
        l->copyRunFenced = true;  // tw2de (2026-10-30): a Full barrier (beforeBufferCopy)
    }

    void Deko3DCommandList::emitBarrier(DkBarrier mode, uint32_t invalidate) {
        // TW2 (2026-11-12, Deko3DOptions::tiledCache): the copy engine reads memory: the tiles flushed first.
        if (mode == DkBarrier_Full && Deko3DGetOptions().tiledCache)
            dkCmdBufTiledCacheOp(cmd, DkTiledCacheOp_Flush);
        {
            // tw2de (2026-10-19): counted for the renderer's report (a load and a store: diagnostics).
            Deko3DStats &st = GetDeko3DStats();
            auto bump = [](std::atomic<uint64_t> &c) { c.store(c.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed); };
            bump(mode == DkBarrier_Full ? st.barriersFull : mode == DkBarrier_Fragments ? st.barriersFragments : st.barriersPrimitives);
            if (invalidate & DkInvalidateFlags_Image)
                bump(st.barriersImageInvalidate);
        }
        dkCmdBufBarrier(cmd, mode, invalidate);
        pendingBarrier = false;
        pendingBarrierMode = DkBarrier_None;
        pendingBarrierInvalidate = 0;
        copyRunFenced = mode == DkBarrier_Full;  // tw2de (2026-10-30): see beforeBufferCopy
    }

    void Deko3DCommandList::dispatch(uint32_t x, uint32_t y, uint32_t z) {
        if (!computePipeline || !computePipeline->valid)
            return;
        flushDescriptorInvalidate();
        // Compute jobs read their uniform data when they run, so the push constants go into fresh transient memory
        // per dispatch (not the graphics stages' pipelined UBO).
        if (computePushSize) {
            void *cpu;
            DkGpuAddr gpu;
            if (transientAlloc(DK_UNIFORM_BUF_ALIGNMENT, DK_UNIFORM_BUF_ALIGNMENT, &cpu, &gpu)) {
                memset(cpu, 0, DK_UNIFORM_BUF_ALIGNMENT);
                memcpy(cpu, computePush, computePushSize);
                computeUbo[PushUboSlot] = {gpu, DK_UNIFORM_BUF_ALIGNMENT};
                computeUboValid |= 1u << PushUboSlot;
                computeUboDirty = true;
            }
        }
        if (computeUboDirty) {
            for (uint32_t s = 0; s < 16; s++) {
                if (((computePipeline->uboMask & computeUboValid) >> s) & 1u)
                    dkCmdBufBindUniformBuffer(cmd, DkStage_Compute, s, computeUbo[s].addr, computeUbo[s].size);
            }
            computeUboDirty = false;
        }
        if (computeSsboDirty) {
            for (uint32_t s = 0; s < 16; s++) {
                if (((computePipeline->ssboMask & computeSsboValid) >> s) & 1u)
                    dkCmdBufBindStorageBuffer(cmd, DkStage_Compute, s, computeSsbo[s].addr, computeSsbo[s].size);
            }
            computeSsboDirty = false;
        }
        beforeWork();
        dkCmdBufDispatchCompute(cmd, x, y, z);
    }

    void Deko3DCommandList::traceRays(uint32_t, uint32_t, uint32_t, RenderBufferReference, const RenderShaderBindingGroupsInfo &) {}

    // The graphics stages' constant and storage buffers each shader reads, bound for the stages that read them when
    // they changed.
    void Deko3DCommandList::bindGraphicsBuffers() {
        const Deko3DGraphicsPipeline *p = graphicsPipeline;
        if ((p->ssboMask[0] | p->ssboMask[1] | p->ssboMask[2]) & (1u << AddressWindowSlot))
            ++statWindowDraws;
        for (int st = 0; st < 3; st++) {
            const uint32_t stageBit = 1u << GraphicsStages[st];
            uint32_t ubo = p->uboMask[st] & graphicsUboValid;
            while (ubo) {
                const uint32_t s = uint32_t(__builtin_ctz(ubo));
                ubo &= ubo - 1;
                if (!(uboBoundStages[s] & stageBit)) {
                    dkCmdBufBindUniformBuffer(cmd, GraphicsStages[st], s, graphicsUbo[s].addr, graphicsUbo[s].size);
                    uboBoundStages[s] |= stageBit;
                }
            }
            uint32_t ssbo = p->ssboMask[st] & graphicsSsboValid;
            while (ssbo) {
                const uint32_t s = uint32_t(__builtin_ctz(ssbo));
                ssbo &= ssbo - 1;
                if (!(ssboBoundStages[s] & stageBit)) {
                    dkCmdBufBindStorageBuffer(cmd, GraphicsStages[st], s, graphicsSsbo[s].addr, graphicsSsbo[s].size);
                    ssboBoundStages[s] |= stageBit;
                }
            }
        }
    }

    // Bound textures: each graphics stage's handles from the shared constants the draw has bound (UBO binding 2), read
    // where the CPU wrote them, bound when they differ from the last ones.
    static constexpr uint32_t SharedUboSlot = 2;

    void Deko3DCommandList::bindTextures() {
        const Deko3DGraphicsPipeline *p = graphicsPipeline;
        if (!(graphicsUboValid & (1u << SharedUboSlot)))
            return;
        const DkGpuAddr addr = graphicsUbo[SharedUboSlot].addr;
        // tw2de (2026-10-19, render-thread proposal 5): pushed shared constants: the renderer's copy.
        if (sharedWords) {
            sharedCpu = sharedWords;
            sharedBase = addr;
            sharedSize = sharedWordsSize;
        } else if (!sharedCpu || addr < sharedBase || addr >= sharedBase + sharedSize) {
            if (!device->findBuffer(addr, sharedBase, sharedSize, sharedCpu)) {
                sharedCpu = nullptr;
                static std::atomic<uint32_t> logged{0};
                if (logged.fetch_add(1) < 8)
                    logf("bound textures: no buffer holds the shared constants at 0x%" PRIx64, addr);
                return;
            }
        }
        const uint8_t *words = sharedCpu + (addr - sharedBase);
        const uint32_t limit = uint32_t(sharedBase + sharedSize - addr);
        for (int st = 0; st < 3; st++) {
            const auto &bindings = p->texBindings[st];
            if (bindings.empty())
                continue;
            DkResHandle handles[32];
            const uint32_t n = std::min<uint32_t>(uint32_t(bindings.size()), 32);
            bool same = n == boundTexCount[st];
            for (uint32_t k = 0; k < n; k++) {
                const Deko3DShaderUsage::TexBinding &b = bindings[k];
                uint32_t texture = 0, sampler = 0;
                if (b.textureWord + 4u <= limit)
                    memcpy(&texture, words + b.textureWord, 4);
                if (b.samplerWord != Deko3DShaderUsage::SamplerNone && b.samplerWord + 4u <= limit)
                    memcpy(&sampler, words + b.samplerWord, 4);
                handles[k] = (texture & 0xFFFFu) | (sampler & 0xFFF00000u);  // TW2 (2026-11-12): bits 16-19 the exponent adjust
                same = same && handles[k] == boundTex[st][k];
            }
            // tw2de (2026-10-19, GPU, txq): the sizes of the bindings the shader reads from the texture size
            // buffer (entry k for the pixel stage, 32 + k for the vertex stage), updated where they changed. Also when
            // the handles are the same: a descriptor slot may hold another texture now.
            if (p->txqMask[st]) {
                const uint32_t base = st == 2 ? 0u : 32u;
                for (uint32_t mask = p->txqMask[st]; mask;) {
                    const uint32_t k = uint32_t(__builtin_ctz(mask));
                    mask &= mask - 1;
                    if (k >= n || k >= 32)
                        continue;
                    const uint32_t id = handles[k] & 0xFFFFFu;
                    uint32_t size[4] = {0, 0, 0, 0};
                    if (boundImageSetObj && id < boundImageSetObj->imageSizes.size()) {
                        const auto &dims = boundImageSetObj->imageSizes[id];
                        size[0] = dims[0];
                        size[1] = dims[1];
                        size[2] = dims[2];
                    }
                    const uint32_t e = base + k;
                    if (((texSizeValid >> e) & 1) && !memcmp(texSizeShadow[e], size, sizeof(size)))
                        continue;
                    dkCmdBufPushConstants(cmd, device->texSizeAddr, Deko3DDevice::TexSizeSize, e * 16, 16, size);
                    memcpy(texSizeShadow[e], size, sizeof(size));
                    texSizeValid |= uint64_t(1) << e;
                }
            }
            if (same)
                continue;
            dkCmdBufBindTextures(cmd, GraphicsStages[st], 0, handles, n);
            memcpy(boundTex[st], handles, n * sizeof(DkResHandle));
            boundTexCount[st] = n;
        }
    }

    void Deko3DCommandList::drawInstanced(uint32_t vertexCount, uint32_t instanceCount, uint32_t startVertex, uint32_t startInstance) {
        if (!graphicsPipeline || !graphicsPipeline->valid)
            return;
        flushDescriptorInvalidate();
        bindGraphicsBuffers();
        if (graphicsPipeline->boundTextures)
            bindTextures();
        beforeWork();
        dkCmdBufDraw(cmd, graphicsPipeline->primitive, vertexCount, instanceCount, startVertex, startInstance);
        ++statDraws;
    }

    // tw2de (2026-12-28, from mf2_nx): see Deko3DDrawInstancedIndirect.
    void Deko3DCommandList::drawIndirect(uint64_t params) {
        if (!graphicsPipeline || !graphicsPipeline->valid || !params)
            return;
        flushDescriptorInvalidate();
        bindGraphicsBuffers();
        if (graphicsPipeline->boundTextures)
            bindTextures();
        beforeWork();
        dkCmdBufDrawIndirect(cmd, graphicsPipeline->primitive, params);
        ++statDraws;
    }

    void Deko3DDrawInstancedIndirect(RenderCommandList *commandList, uint64_t params) {
        if (g_deko3dWritten.list && commandList == g_deko3dWritten.list) {
            g_deko3dWritten.to->drawIndirect(params);
            return;
        }
        if (Deko3DCommandList *cl = static_cast<Deko3DCommandList *>(commandList))
            cl->drawIndirect(params);
    }

    void Deko3DCommandList::drawIndexedInstanced(uint32_t indexCount, uint32_t instanceCount, uint32_t startIndex, int32_t baseVertex, uint32_t startInstance) {
        if (!graphicsPipeline || !graphicsPipeline->valid || !indexAddress)
            return;
        flushDescriptorInvalidate();
        const bool repeats = nextRepeats && drawnPipeline == graphicsPipeline;
        nextRepeats = false;
        if (!repeats) {
            bindGraphicsBuffers();
            if (graphicsPipeline->boundTextures)
                bindTextures();
            drawnPipeline = graphicsPipeline;
        }
        beforeWork();
        dkCmdBufDrawIndexed(cmd, graphicsPipeline->primitive, indexCount, instanceCount, startIndex, baseVertex, startInstance);
        ++statDraws;
    }

    void Deko3DDrawMesh(RenderCommandList *commandList, const Deko3DMesh &mesh) {
        if (g_deko3dWritten.list && commandList == g_deko3dWritten.list) {
            g_deko3dWritten.to->mesh(mesh);
            return;
        }
        Deko3DCommandList *cl = static_cast<Deko3DCommandList *>(commandList);
        const Deko3DBuffer *b = static_cast<const Deko3DBuffer *>(mesh.stream.buffer.ref);
        const DkBufExtents e = (b && b->block) ? DkBufExtents{b->gpu + mesh.stream.buffer.offset, std::max<uint32_t>(mesh.stream.size, 4)}
                                               : DkBufExtents{cl->device->zeroAddr, Deko3DDevice::ZeroSize};
        if (e.addr != cl->meshStream.addr || e.size != cl->meshStream.size) {
            dkCmdBufBindVtxBuffers(cl->cmd, 0, &e, 1);
            cl->meshStream = e;
        }
        cl->Deko3DCommandList::setIndexBuffer(&mesh.indices);
        if (mesh.repeats)
            cl->nextRepeats = true;
        cl->Deko3DCommandList::drawIndexedInstanced(mesh.indexCount, mesh.instanceCount, 0, 0, 0);
    }

    void *Deko3DPushUniformSpace(RenderCommandList *commandList, uint64_t address, uint32_t uboSize, uint32_t offset, uint32_t size) {
        if (g_deko3dWritten.list && commandList == g_deko3dWritten.list)
            return g_deko3dWritten.to->pushUniformSpace(address, uboSize, offset, size);
        return nullptr;
    }

    void Deko3DNextDrawRepeats(RenderCommandList *commandList) {
        if (g_deko3dWritten.list && commandList == g_deko3dWritten.list) {
            g_deko3dWritten.to->nextRepeats();
            return;
        }
        if (Deko3DCommandList *cl = static_cast<Deko3DCommandList *>(commandList))
            cl->nextRepeats = true;
    }

    void Deko3DCommandList::setPipeline(const RenderPipeline *pipeline) {
        const Deko3DPipeline *base = static_cast<const Deko3DPipeline *>(pipeline);
        if (base == nullptr)
            return;
        if (base->type == Deko3DPipeline::Type::Compute) {
            const Deko3DComputePipeline *p = static_cast<const Deko3DComputePipeline *>(base);
            if (p != computePipeline && p->valid) {
                dkCmdBufBindShaders(cmd, DkStageFlag_Compute, &p->shader, 1);
                computeUboDirty = computeSsboDirty = true;
            }
            computePipeline = p;
            return;
        }
        const Deko3DGraphicsPipeline *p = static_cast<const Deko3DGraphicsPipeline *>(base);
        if (p == graphicsPipeline)
            return;
        graphicsPipeline = p;
        if (!p->valid)
            return;
        // tw2de (2026-10-19): a load and a store (a lost count is possible between two recording threads), not
        // an exclusive read-modify-write loop: the A57 has no LSE atomics.
        auto bump = [](std::atomic<uint64_t> &c) { c.store(c.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed); };
        bump(GetDeko3DStats().pipelineBinds);
        // Shaders: rebound when any stage differs (absent stages are disabled by the bind).
        const DkShader *const *want = p->stageShaders;  // tw2de: kept at creation
        if (want[0] != boundShaders[0] || want[1] != boundShaders[1] || want[2] != boundShaders[2]) {
            dkCmdBufBindShaders(cmd, DkStageFlag_GraphicsMask, p->shaders, p->shaderCount);
            boundShaders[0] = want[0];
            boundShaders[1] = want[1];
            boundShaders[2] = want[2];
            // A new program in a stage reads its constant buffers from the stage's bindings, which stay; nothing to
            // rebind.
        }
        if (p->stateHash != boundStateHash) {
            bump(GetDeko3DStats().stateBinds);
            // tw2de (2026-10-19, CPU proposal 13): only the groups whose state differs from what is bound (a group
            // the GPU already holds is a redundant command). The stencil values and the depth bias are left as they
            // are by a pipeline that does not set them (no stencil, a dynamic bias), as before; the dynamic setters
            // make their groups unknown, so the next pipeline that sets them does.
            auto changed = [&](uint32_t g) {
                if (boundGroups[g] == p->groupHash[g])
                    return false;
                boundGroups[g] = p->groupHash[g];
                return true;
            };
            if (changed(0))
                dkCmdBufBindRasterizerState(cmd, &p->rasterizer);
            if (changed(1)) {
                dkCmdBufBindMultisampleState(cmd, &p->multisample);
                // tw2de (2026-10-21): the hardware's sample mask has 16 bits; D3D's default 0xFFFFFFFF as it is
                // is a method error ([b197:3ef] = 0xffffffff: the queue's first fault on the console).
                dkCmdBufSetSampleMask(cmd, p->sampleMask & 0xFFFFu);
            }
            if (changed(2))
                dkCmdBufBindColorState(cmd, &p->color);
            if (changed(3)) {
                if (extraWriteMask) {
                    // tw2de (2026-11-06, Deko3DSetExtraWriteMask): the targets past the pipeline's own as asked.
                    DkColorWriteState w = p->colorWrite;
                    for (uint32_t i = p->blendCount; i < 8; i++)
                        dkColorWriteStateSetMask(&w, i, (extraWriteMask >> (4 * i)) & 0xF);
                    dkCmdBufBindColorWriteState(cmd, &w);
                } else {
                    dkCmdBufBindColorWriteState(cmd, &p->colorWrite);
                }
            }
            if (p->blendCount && changed(4)) {
                dkCmdBufBindBlendStates(cmd, 0, p->blend, p->blendCount);
                // deko3d 0.5.0's FuncAlphaDst (see blendWords): the six registers of each target again.
                for (uint32_t i = 0; i < p->blendCount; i++)
                    dkCmdBufReplayCmds(cmd, p->blendWords[i], 7);
            }
            if (changed(5))
                dkCmdBufBindDepthStencilState(cmd, &p->depthStencil);
            if (p->stencilEnabled && changed(6))
                dkCmdBufSetStencil(cmd, DkFace_FrontAndBack, p->stencilWriteMask, p->stencilReference, p->stencilReadMask);
            if (!p->dynamicDepthBias && changed(7))
                dkCmdBufSetDepthBias(cmd, p->depthBias, p->depthBiasClamp, p->slopeScaledDepthBias);
            // Always, also with none: deko3d makes the attributes after the last one given constants and disables the
            // buffers after the last one, so a pipeline without vertex input leaves no earlier attribute fetching from
            // a buffer that may be gone. (tw2de: with the same attributes and buffers as bound, nothing to do.)
            if (changed(8)) {
                dkCmdBufBindVtxAttribState(cmd, p->attribs, p->attribCount);
                dkCmdBufBindVtxBufferState(cmd, p->vtxBuffers, p->vtxBufferCount);
            }
            boundStateHash = p->stateHash;
        }
    }

    void Deko3DCommandList::setComputePipelineLayout(const RenderPipelineLayout *pipelineLayout) {
        computeLayout = static_cast<const Deko3DPipelineLayout *>(pipelineLayout);
    }

    void Deko3DCommandList::setComputePushConstants(uint32_t rangeIndex, const void *data, uint32_t offset, uint32_t size) {
        if (!computeLayout || rangeIndex >= computeLayout->pushRanges.size())
            return;
        const RenderPushConstantRange &r = computeLayout->pushRanges[rangeIndex];
        if (size == 0)
            size = r.size;
        const uint32_t at = r.offset + offset;
        if (at + size > sizeof(computePush))
            return;
        memcpy(computePush + at, data, size);
        computePushSize = std::max(computePushSize, at + size);
    }

    // A descriptor set's tables and buffers into the bindings: the image and sampler tables are deko3d's descriptor
    // sets (one of each is bound at a time, for every stage), the buffers go to UBO / SSBO slots by the layout.
    static void bindSetTables(Deko3DCommandList &cl, const Deko3DDescriptorSet *set) {
        if (set->imageBlock) {
            const DkGpuAddr addr = dkMemBlockGetGpuAddr(set->imageBlock);
            if (addr != cl.boundImageSet || set->imageCount != cl.boundImageCount) {
                dkCmdBufBindImageDescriptorSet(cl.cmd, addr, set->imageCount);
                cl.boundImageSet = addr;
                cl.boundImageCount = set->imageCount;
            }
            cl.boundImageSetObj = set;  // tw2de (2026-10-19, txq): its sizes
        }
        if (set->samplerBlock) {
            const DkGpuAddr addr = dkMemBlockGetGpuAddr(set->samplerBlock);
            if (addr != cl.boundSamplerSet || set->samplerCount != cl.boundSamplerCount) {
                dkCmdBufBindSamplerDescriptorSet(cl.cmd, addr, set->samplerCount);
                cl.boundSamplerSet = addr;
                cl.boundSamplerCount = set->samplerCount;
            }
        }
    }

    static bool isConstantRange(RenderDescriptorRangeType t) {
        return t == RenderDescriptorRangeType::CONSTANT_BUFFER || t == RenderDescriptorRangeType::CONSTANT_BUFFER_DYNAMIC;
    }

    static bool isStorageRange(RenderDescriptorRangeType t) {
        switch (t) {
        case RenderDescriptorRangeType::STRUCTURED_BUFFER:
        case RenderDescriptorRangeType::READ_WRITE_STRUCTURED_BUFFER:
        case RenderDescriptorRangeType::BYTE_ADDRESS_BUFFER:
        case RenderDescriptorRangeType::READ_WRITE_BYTE_ADDRESS_BUFFER:
        case RenderDescriptorRangeType::FORMATTED_BUFFER:
        case RenderDescriptorRangeType::READ_WRITE_FORMATTED_BUFFER:
            return true;
        default:
            return false;
        }
    }

    static void bindSetBuffers(const Deko3DPipelineLayout *layout, uint32_t setIndex, const Deko3DDescriptorSet *set,
                               const uint32_t *dynamicOffsets, uint32_t dynamicOffsetsCount,
                               DkBufExtents *ubo, uint32_t &uboValid, uint32_t *uboBound,
                               DkBufExtents *ssbo, uint32_t &ssboValid, uint32_t *ssboBound) {
        if (!layout || setIndex >= layout->sets.size() || set->buffers.empty())
            return;
        uint32_t dynamicIndex = 0;
        for (const Deko3DPipelineLayout::Range &r : layout->sets[setIndex].ranges) {
            const bool constant = isConstantRange(r.type);
            const bool storage = isStorageRange(r.type);
            if (!constant && !storage)
                continue;
            for (uint32_t i = 0; i < r.count; i++) {
                const uint32_t d = r.descriptorIndex + i;
                const uint32_t slot = r.slot + i;
                if (d >= set->buffers.size() || slot >= 16)
                    break;
                DkBufExtents e = set->buffers[d];
                if (r.type == RenderDescriptorRangeType::CONSTANT_BUFFER_DYNAMIC && dynamicIndex < dynamicOffsetsCount)
                    e.addr += dynamicOffsets[dynamicIndex++];
                DkBufExtents *dst = constant ? ubo : ssbo;
                uint32_t &valid = constant ? uboValid : ssboValid;
                uint32_t *bound = constant ? uboBound : ssboBound;
                if (!(valid & (1u << slot)) || dst[slot].addr != e.addr || dst[slot].size != e.size) {
                    dst[slot] = e;
                    valid |= 1u << slot;
                    if (bound)
                        bound[slot] = 0;
                }
            }
        }
    }

    void Deko3DCommandList::setComputeDescriptorSet(RenderDescriptorSet *descriptorSet, uint32_t setIndex) {
        const Deko3DDescriptorSet *set = static_cast<const Deko3DDescriptorSet *>(descriptorSet);
        if (!set)
            return;
        bindSetTables(*this, set);
        const uint32_t uboBefore = computeUboValid, ssboBefore = computeSsboValid;
        DkBufExtents uboOld[16], ssboOld[16];
        memcpy(uboOld, computeUbo, sizeof(uboOld));
        memcpy(ssboOld, computeSsbo, sizeof(ssboOld));
        bindSetBuffers(computeLayout, setIndex, set, nullptr, 0, computeUbo, computeUboValid, nullptr, computeSsbo, computeSsboValid, nullptr);
        if (computeUboValid != uboBefore || memcmp(uboOld, computeUbo, sizeof(uboOld)) != 0)
            computeUboDirty = true;
        if (computeSsboValid != ssboBefore || memcmp(ssboOld, computeSsbo, sizeof(ssboOld)) != 0)
            computeSsboDirty = true;
    }

    void Deko3DCommandList::setGraphicsPipelineLayout(const RenderPipelineLayout *pipelineLayout) {
        graphicsLayout = static_cast<const Deko3DPipelineLayout *>(pipelineLayout);
    }

    void Deko3DCommandList::setGraphicsPushConstants(uint32_t rangeIndex, const void *data, uint32_t offset, uint32_t size) {
        if (!graphicsLayout || rangeIndex >= graphicsLayout->pushRanges.size())
            return;
        const RenderPushConstantRange &r = graphicsLayout->pushRanges[rangeIndex];
        if (size == 0)
            size = r.size;
        const uint32_t at = r.offset + offset;
        if (at + size > Deko3DDevice::PushSize)
            return;
        // Pipelined: draws before this one keep the old values (deko3d's push constants).
        dkCmdBufPushConstants(cmd, device->pushAddr, Deko3DDevice::PushSize, at, alignUp(size, 4), data);
    }

    void Deko3DCommandList::setGraphicsDescriptorSet(RenderDescriptorSet *descriptorSet, uint32_t setIndex) {
        const Deko3DDescriptorSet *set = static_cast<const Deko3DDescriptorSet *>(descriptorSet);
        if (!set)
            return;
        bindSetTables(*this, set);
        bindSetBuffers(graphicsLayout, setIndex, set, nullptr, 0, graphicsUbo, graphicsUboValid, uboBoundStages, graphicsSsbo, graphicsSsboValid, ssboBoundStages);
    }

    void Deko3DCommandList::setGraphicsDescriptorSetDynamic(RenderDescriptorSet *descriptorSet, uint32_t setIndex, const uint32_t *dynamicOffsets, uint32_t dynamicOffsetsCount) {
        const Deko3DDescriptorSet *set = static_cast<const Deko3DDescriptorSet *>(descriptorSet);
        if (!set)
            return;
        bindSetTables(*this, set);
        bindSetBuffers(graphicsLayout, setIndex, set, dynamicOffsets, dynamicOffsetsCount, graphicsUbo, graphicsUboValid, uboBoundStages, graphicsSsbo, graphicsSsboValid, ssboBoundStages);
    }

    void Deko3DCommandList::setGraphicsRootDescriptor(RenderBufferReference, uint32_t) {}
    void Deko3DCommandList::setRaytracingPipelineLayout(const RenderPipelineLayout *) {}
    void Deko3DCommandList::setRaytracingPushConstants(uint32_t, const void *, uint32_t, uint32_t) {}
    void Deko3DCommandList::setRaytracingDescriptorSet(RenderDescriptorSet *, uint32_t) {}

    void Deko3DCommandList::setIndexBuffer(const RenderIndexBufferView *view) {
        if (!view || !view->buffer.ref) {
            indexAddress = 0;
            return;
        }
        const Deko3DBuffer *b = static_cast<const Deko3DBuffer *>(view->buffer.ref);
        indexFormat = view->format == RenderFormat::R32_UINT ? DkIdxFormat_Uint32 : view->format == RenderFormat::R8_UINT ? DkIdxFormat_Uint8 : DkIdxFormat_Uint16;
        const DkGpuAddr addr = b->gpu + view->buffer.offset;
        if (addr != indexAddress || indexFormat != boundIndexFormat) {
            dkCmdBufBindIdxBuffer(cmd, indexFormat, addr);
            indexAddress = addr;
            boundIndexFormat = indexFormat;
        }
    }

    void Deko3DCommandList::setVertexBuffers(uint32_t startSlot, const RenderVertexBufferView *views, uint32_t viewCount, const RenderInputSlot *inputSlots) {
        // The strides are the pipeline's (as the Vulkan back end, which ignores inputSlots); a missing buffer reads the
        // device's zero buffer, as Vulkan's null buffer.
        (void)inputSlots;
        DkBufExtents extents[16];
        const uint32_t count = std::min<uint32_t>(viewCount, 16 - std::min<uint32_t>(startSlot, 16));
        for (uint32_t i = 0; i < count; i++) {
            const Deko3DBuffer *b = static_cast<const Deko3DBuffer *>(views[i].buffer.ref);
            extents[i] = (b && b->block) ? DkBufExtents{b->gpu + views[i].buffer.offset, std::max<uint32_t>(views[i].size, 4)}
                                         : DkBufExtents{device->zeroAddr, Deko3DDevice::ZeroSize};
        }
        if (count)
            dkCmdBufBindVtxBuffers(cmd, startSlot, extents, count);
        if (startSlot == 0)
            meshStream = {0, 0};
    }

    // ViewportTransform registers (method 0x280 + 8 * viewport): ScaleY at +1, TranslateY at +4.
    static uint32_t floatBits(float f) {
        uint32_t u;
        memcpy(&u, &f, sizeof(u));
        return u;
    }

    void Deko3DCommandList::setViewports(const RenderViewport *vps, uint32_t count) {
        count = std::min<uint32_t>(count, 16);
        bool flipped = false;
        for (uint32_t i = 0; i < count; i++) {
            const RenderViewport &v = vps[i];
            DkViewport &d = viewports[i];
            // A negative height is a flipped viewport (D3D's and Vulkan's); deko3d derives its clip rectangle from the
            // height, so it gets the positive one and the transform's y is written after (below).
            d.x = v.x;
            d.width = v.width;
            d.y = v.height < 0.0f ? v.y + v.height : v.y;
            d.height = std::fabs(v.height);
            d.near = v.minDepth;
            d.far = v.maxDepth;
            flipped = flipped || v.height < 0.0f;
        }
        viewportCount = count;
        dkCmdBufSetViewports(cmd, 0, viewports, count);
        if (flipped) {
            for (uint32_t i = 0; i < count; i++) {
                if (vps[i].height >= 0.0f)
                    continue;
                // deko3d's transform with the upper-left origin: scaleY = -h/2, translateY = y + h/2 (y and h of the
                // positive viewport). The flipped one mirrors it: +h/2 around the same centre.
                const float half = 0.5f * viewports[i].height;
                const uint32_t words[2] = {(1u << 29) | (1u << 16) | (0x281u + 8u * i), floatBits(half)};
                dkCmdBufReplayCmds(cmd, words, 2);
            }
        }
    }

    void Deko3DCommandList::setScissors(const RenderRect *rects, uint32_t count) {
        count = std::min<uint32_t>(count, 16);
        for (uint32_t i = 0; i < count; i++) {
            const RenderRect &r = rects[i];
            DkScissor &s = scissors[i];
            s.x = uint32_t(std::max(r.left, 0));
            s.y = uint32_t(std::max(r.top, 0));
            s.width = uint32_t(std::max(r.right - std::max(r.left, 0), 0));
            s.height = uint32_t(std::max(r.bottom - std::max(r.top, 0), 0));
        }
        scissorCount = count;
        dkCmdBufSetScissors(cmd, 0, scissors, count);
    }

    void Deko3DCommandList::restoreScissors() {
        if (scissorCount)
            dkCmdBufSetScissors(cmd, 0, scissors, scissorCount);
        else {
            const DkScissor all = {0, 0, 16384, 16384};
            dkCmdBufSetScissors(cmd, 0, &all, 1);
        }
    }

    // The framebuffer sRGB register (Maxwell 0x56E) deko3d 0.5.0 never writes (SwitchWakerHD).
    static void writeFramebufferSrgb(DkCmdBuf cmd, bool srgb) {
        const uint32_t words[2] = {(1u << 29) | (1u << 16) | 0x56Eu, srgb ? 1u : 0u};
        dkCmdBufReplayCmds(cmd, words, 2);
    }

    void Deko3DCommandList::setFramebuffer(const RenderFramebuffer *fb) {
        // Bound every time: an application can free a framebuffer and make another at the same address.
        const Deko3DFramebuffer *f = static_cast<const Deko3DFramebuffer *>(fb);
        framebuffer = f;
        if (!f)
            return;
#if defined(PLUME_DEKO3D_GUARDS)
        if (g_traceTargets.fetch_add(1) < 40)
            logf("trace targets: %u colour (%ux%u, format %d%s), depth %s", f->colorCount, f->width, f->height,
                 f->colorCount ? int(f->colors[0].format ? f->colors[0].format : f->colors[0].pImage ? 0 : -1) : -1,
                 f->colorCount && f->srgb[0] ? ", sRGB" : "", f->hasDepth ? "yes" : "no");
#endif
        const DkImageView *colors[8];
        for (uint32_t i = 0; i < f->colorCount; i++)
            colors[i] = &f->colors[i];
        beforeWork();
        dkCmdBufBindRenderTargets(cmd, colors, f->colorCount, f->hasDepth ? &f->depth : nullptr);
        writeFramebufferSrgb(cmd, f->colorCount && f->srgb[0]);
    }

    void Deko3DCommandList::setDepthBias(float depthBias, float depthBiasClamp, float slopeScaledDepthBias) {
        dkCmdBufSetDepthBias(cmd, depthBias, depthBiasClamp, slopeScaledDepthBias);
        boundGroups[7] = 0;  // tw2de (2026-10-19): unknown for the next pipeline that sets a bias
    }

    void Deko3DCommandList::setStencilReference(uint32_t reference) {
        const Deko3DGraphicsPipeline *p = graphicsPipeline;
        dkCmdBufSetStencil(cmd, DkFace_FrontAndBack, p ? p->stencilWriteMask : 0xFF, uint8_t(reference), p ? p->stencilReadMask : 0xFF);
        boundGroups[6] = 0;  // tw2de (2026-10-19): unknown for the next pipeline that sets the stencil values
    }

    void Deko3DCommandList::clearColor(uint32_t attachmentIndex, RenderColor color, const RenderRect *rects, uint32_t rectsCount) {
#if defined(PLUME_DEKO3D_GUARDS)
        if (g_traceClears.fetch_add(1) < 40) {
            const Deko3DFramebuffer *f = framebuffer;
            logf("trace clear: target %u of %u (%ux%u, image format %d) to (%.3f %.3f %.3f %.3f), %u rects%s", attachmentIndex,
                 f ? f->colorCount : 0, f ? f->width : 0, f ? f->height : 0,
                 f && attachmentIndex < f->colorCount ? int(f->colors[attachmentIndex].pImage ? 0 : -1) : -2, color.r, color.g,
                 color.b, color.a, rectsCount, rectsCount ? "" : " (whole target)");
        }
#endif
        // deko3d's clears go through scissor 0 (it enables the clear's scissor flag): a rectangle is a scissor.
        if (rectsCount == 0) {
            const DkScissor all = {0, 0, 16384, 16384};
            dkCmdBufSetScissors(cmd, 0, &all, 1);
            beforeWork();
            dkCmdBufClearColorFloat(cmd, attachmentIndex, DkColorMask_RGBA, color.r, color.g, color.b, color.a);
        }
        else {
            for (uint32_t i = 0; i < rectsCount; i++) {
                const RenderRect &r = rects[i];
                const DkScissor s = {uint32_t(std::max(r.left, 0)), uint32_t(std::max(r.top, 0)),
                                     uint32_t(std::max(r.right - r.left, 0)), uint32_t(std::max(r.bottom - r.top, 0))};
                dkCmdBufSetScissors(cmd, 0, &s, 1);
                beforeWork();
                dkCmdBufClearColorFloat(cmd, attachmentIndex, DkColorMask_RGBA, color.r, color.g, color.b, color.a);
            }
        }
        restoreScissors();
    }

    void Deko3DCommandList::clearDepthStencil(bool clearDepth, bool clearStencil, float depthValue, uint32_t stencilValue, const RenderRect *rects, uint32_t rectsCount) {
        if (rectsCount == 0) {
            const DkScissor all = {0, 0, 16384, 16384};
            dkCmdBufSetScissors(cmd, 0, &all, 1);
            beforeWork();
            dkCmdBufClearDepthStencil(cmd, clearDepth, depthValue, clearStencil ? 0xFF : 0, uint8_t(stencilValue));
        }
        else {
            for (uint32_t i = 0; i < rectsCount; i++) {
                const RenderRect &r = rects[i];
                const DkScissor s = {uint32_t(std::max(r.left, 0)), uint32_t(std::max(r.top, 0)),
                                     uint32_t(std::max(r.right - r.left, 0)), uint32_t(std::max(r.bottom - r.top, 0))};
                dkCmdBufSetScissors(cmd, 0, &s, 1);
                beforeWork();
                dkCmdBufClearDepthStencil(cmd, clearDepth, depthValue, clearStencil ? 0xFF : 0, uint8_t(stencilValue));
            }
        }
        restoreScissors();
    }

    void Deko3DCommandList::copyBufferRegion(RenderBufferReference dst, RenderBufferReference src, uint64_t size) {
        const Deko3DBuffer *d = static_cast<const Deko3DBuffer *>(dst.ref);
        const Deko3DBuffer *s = static_cast<const Deko3DBuffer *>(src.ref);
        if (!d || !s || size == 0)
            return;
        beforeBufferCopy();
        GetDeko3DStats().copyBuffer.store(GetDeko3DStats().copyBuffer.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);  // tw2de (2026-10-19)
        dkCmdBufCopyBuffer(cmd, s->gpu + src.offset, d->gpu + dst.offset, uint32_t(size));
    }

    static DkImageView subresourceView(const Deko3DTexture *t, uint32_t mip, uint32_t layer) {
        DkImageView v = t->defaultView();
        v.mipLevelOffset = uint8_t(mip);
        v.mipLevelCount = 1;
        if (t->type == DkImageType_2DArray || t->type == DkImageType_Cubemap || t->type == DkImageType_CubemapArray ||
            t->type == DkImageType_1DArray || t->type == DkImageType_2DMSArray) {
            v.layerOffset = uint16_t(layer);
            v.layerCount = 1;
        }
        return v;
    }

    static uint32_t mipDim(uint32_t d, uint32_t mip) { return std::max<uint32_t>(d >> mip, 1); }

    // Bytes per block of a plume format, and its block width (1 for uncompressed).
    static uint32_t blockBytes(RenderFormat f) {
        switch (f) {
        case RenderFormat::BC1_TYPELESS: case RenderFormat::BC1_UNORM: case RenderFormat::BC1_UNORM_SRGB:
        case RenderFormat::BC4_TYPELESS: case RenderFormat::BC4_UNORM: case RenderFormat::BC4_SNORM:
            return 8;
        case RenderFormat::BC2_TYPELESS: case RenderFormat::BC2_UNORM: case RenderFormat::BC2_UNORM_SRGB:
        case RenderFormat::BC3_TYPELESS: case RenderFormat::BC3_UNORM: case RenderFormat::BC3_UNORM_SRGB:
        case RenderFormat::BC5_TYPELESS: case RenderFormat::BC5_UNORM: case RenderFormat::BC5_SNORM:
        case RenderFormat::BC6H_TYPELESS: case RenderFormat::BC6H_UF16: case RenderFormat::BC6H_SF16:
        case RenderFormat::BC7_TYPELESS: case RenderFormat::BC7_UNORM: case RenderFormat::BC7_UNORM_SRGB:
            return 16;
        default:
            return RenderFormatSize(f);
        }
    }

    void Deko3DCommandList::copyTextureRegion(const RenderTextureCopyLocation &dstLoc, const RenderTextureCopyLocation &srcLoc, uint32_t dstX, uint32_t dstY, uint32_t dstZ, const RenderBox *srcBox) {
#if defined(PLUME_DEKO3D_GUARDS)
        if (g_traceCopies.fetch_add(1) < 60) {
            auto describe = [](const RenderTextureCopyLocation &l, char *out, size_t n) {
                if (l.type == RenderTextureCopyType::PLACED_FOOTPRINT)
                    snprintf(out, n, "buffer (%ux%u, format %d, row %u texels)", l.placedFootprint.width, l.placedFootprint.height,
                             int(l.placedFootprint.format), l.placedFootprint.rowWidth);
                else {
                    const Deko3DTexture *t = static_cast<const Deko3DTexture *>(l.texture);
                    snprintf(out, n, "texture %p (%ux%u, format %d, mip %u layer %u)", (const void *)t, t ? t->desc.width : 0,
                             t ? t->desc.height : 0, t ? int(t->desc.format) : -1, l.subresource.mipLevel, l.subresource.arrayIndex);
                }
            };
            char a[160], b[160];
            describe(srcLoc, a, sizeof(a));
            describe(dstLoc, b, sizeof(b));
            logf("trace copy: %s -> %s at (%u, %u, %u)%s", a, b, dstX, dstY, dstZ, srcBox ? " (box)" : "");
        }
#endif
        if (dstLoc.type == RenderTextureCopyType::SUBRESOURCE && srcLoc.type == RenderTextureCopyType::PLACED_FOOTPRINT) {
            const Deko3DTexture *t = static_cast<const Deko3DTexture *>(dstLoc.texture);
            const Deko3DBuffer *b = static_cast<const Deko3DBuffer *>(srcLoc.buffer);
            if (!t || !t->valid || !b)
                return;
            const auto &fp = srcLoc.placedFootprint;
            const uint32_t bw = RenderFormatBlockWidth(t->desc.format);
            const uint32_t rowBytes = (fp.rowWidth + bw - 1) / bw * blockBytes(t->desc.format);
            const uint32_t rows = (fp.height + bw - 1) / bw;
            const DkCopyBuf src = {b->gpu + fp.offset, rowBytes, rowBytes * rows};
            DkImageView v = subresourceView(t, dstLoc.subresource.mipLevel, dstLoc.subresource.arrayIndex);
            const bool layered = t->type == DkImageType_3D;
            const DkImageRect rect = {dstX, dstY, layered ? dstZ : 0, fp.width, fp.height, std::max<uint32_t>(fp.depth, 1)};
            beforeWork();
            GetDeko3DStats().copyUpload.store(GetDeko3DStats().copyUpload.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);  // tw2de (2026-10-19)
            dkCmdBufCopyBufferToImage(cmd, &src, &v, &rect, 0);
            invalidateZcullAfterCopy(t);  // tw2de (2026-10-18): an upload into a depth target, the same as a copy
        }
        else if (dstLoc.type == RenderTextureCopyType::PLACED_FOOTPRINT && srcLoc.type == RenderTextureCopyType::SUBRESOURCE) {
            const Deko3DTexture *t = static_cast<const Deko3DTexture *>(srcLoc.texture);
            const Deko3DBuffer *b = static_cast<const Deko3DBuffer *>(dstLoc.buffer);
            if (!t || !t->valid || !b)
                return;
            const auto &fp = dstLoc.placedFootprint;
            const uint32_t bw = RenderFormatBlockWidth(t->desc.format);
            const uint32_t rowBytes = (fp.rowWidth + bw - 1) / bw * blockBytes(t->desc.format);
            const uint32_t rows = (fp.height + bw - 1) / bw;
            const DkCopyBuf dst = {b->gpu + fp.offset, rowBytes, rowBytes * rows};
            DkImageView v = subresourceView(t, srcLoc.subresource.mipLevel, srcLoc.subresource.arrayIndex);
            DkImageRect rect;
            if (srcBox)
                rect = {uint32_t(srcBox->left), uint32_t(srcBox->top), uint32_t(srcBox->front), uint32_t(srcBox->right - srcBox->left),
                        uint32_t(srcBox->bottom - srcBox->top), uint32_t(std::max(srcBox->back - srcBox->front, 1))};
            else
                rect = {0, 0, 0, fp.width, fp.height, std::max<uint32_t>(fp.depth, 1)};
            // The copy engine finishes, and its writes leave the GPU's L2, before the CPU reads them (after a fence).
            beforeWork();
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
            beforeWork();
            GetDeko3DStats().copyReadback.store(GetDeko3DStats().copyReadback.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);  // tw2de (2026-10-19)
            dkCmdBufCopyImageToBuffer(cmd, &v, &rect, &dst, 0);
            beforeWork();
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_L2Cache);
        }
        else {
            const Deko3DTexture *dt = static_cast<const Deko3DTexture *>(dstLoc.texture);
            const Deko3DTexture *st = static_cast<const Deko3DTexture *>(srcLoc.texture);
            if (!dt || !st || !dt->valid || !st->valid)
                return;
            DkImageView dv = subresourceView(dt, dstLoc.subresource.mipLevel, dstLoc.subresource.arrayIndex);
            DkImageView sv = subresourceView(st, srcLoc.subresource.mipLevel, srcLoc.subresource.arrayIndex);
            DkImageRect srect;
            if (srcBox)
                srect = {uint32_t(srcBox->left), uint32_t(srcBox->top), uint32_t(srcBox->front), uint32_t(srcBox->right - srcBox->left),
                         uint32_t(srcBox->bottom - srcBox->top), uint32_t(std::max(srcBox->back - srcBox->front, 1))};
            else
                srect = {0, 0, 0, mipDim(st->desc.width, srcLoc.subresource.mipLevel), mipDim(st->desc.height, srcLoc.subresource.mipLevel),
                         st->type == DkImageType_3D ? mipDim(st->desc.depth, srcLoc.subresource.mipLevel) : 1};
            const DkImageRect drect = {dstX, dstY, dt->type == DkImageType_3D ? dstZ : 0, srect.width, srect.height, srect.depth};
            beforeWork();
            GetDeko3DStats().copyImage.store(GetDeko3DStats().copyImage.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);  // tw2de (2026-10-19)
            dkCmdBufCopyImage(cmd, &sv, &srect, &dv, &drect, 0);
            invalidateZcullAfterCopy(dt);
        }
    }

    void Deko3DCommandList::invalidateZcullAfterCopy(const Deko3DTexture *dst) {
        // tw2de (2026-10-18): deko3d drops the Zcull data only when another depth target is bound; a copy into the
        // bound one (the copy engine does not update Zcull) leaves it describing the old depth, which would cull draws
        // the new depth passes.
        // tw2de (2026-10-27): braces: the barrier was outside the 'if' (indented as inside), so every copy got it.
        if (Deko3DGetOptions().zcull && (dst->desc.flags & RenderTextureFlag::DEPTH_TARGET)) {
            flushBarriers();
            dkCmdBufBarrier(cmd, DkBarrier_None, DkInvalidateFlags_Zcull);
        }
    }

    void Deko3DCommandList::copyBuffer(const RenderBuffer *dst, const RenderBuffer *src) {
        const Deko3DBuffer *d = static_cast<const Deko3DBuffer *>(dst);
        const Deko3DBuffer *s = static_cast<const Deko3DBuffer *>(src);
        if (!d || !s)
            return;
        beforeBufferCopy();
        GetDeko3DStats().copyBuffer.store(GetDeko3DStats().copyBuffer.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);  // tw2de (2026-10-19)
        dkCmdBufCopyBuffer(cmd, s->gpu, d->gpu, uint32_t(std::min(d->desc.size, s->desc.size)));
    }

    void Deko3DCommandList::copyTexture(const RenderTexture *dst, const RenderTexture *src) {
        const Deko3DTexture *dt = static_cast<const Deko3DTexture *>(dst);
        const Deko3DTexture *st = static_cast<const Deko3DTexture *>(src);
        if (!dt || !st || !dt->valid || !st->valid)
            return;
        const uint32_t levels = std::min(std::max<uint32_t>(dt->desc.mipLevels, 1), std::max<uint32_t>(st->desc.mipLevels, 1));
        const uint32_t layers = std::max<uint32_t>(std::min(dt->desc.arraySize, st->desc.arraySize), 1);
        for (uint32_t m = 0; m < levels; m++) {
            for (uint32_t l = 0; l < layers; l++) {
                DkImageView dv = subresourceView(dt, m, l);
                DkImageView sv = subresourceView(st, m, l);
                const DkImageRect r = {0, 0, 0, mipDim(st->desc.width, m), mipDim(st->desc.height, m),
                                       st->type == DkImageType_3D ? mipDim(st->desc.depth, m) : 1};
                beforeWork();
                GetDeko3DStats().copyImage.store(GetDeko3DStats().copyImage.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);  // tw2de (2026-10-19)
                dkCmdBufCopyImage(cmd, &sv, &r, &dv, &r, 0);
            }
        }
        invalidateZcullAfterCopy(dt);
    }

    void Deko3DCommandList::resolveTexture(const RenderTexture *dst, const RenderTexture *src) {
        const Deko3DTexture *dt = static_cast<const Deko3DTexture *>(dst);
        const Deko3DTexture *st = static_cast<const Deko3DTexture *>(src);
        if (!dt || !st || !dt->valid || !st->valid)
            return;
        DkImageView dv = dt->defaultView();
        DkImageView sv = st->defaultView();
        beforeWork();
        GetDeko3DStats().copyResolve.store(GetDeko3DStats().copyResolve.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);  // tw2de (2026-10-19)
        dkCmdBufResolveImage(cmd, &sv, &dv);
        invalidateZcullAfterCopy(dt);
    }

    void Deko3DCommandList::resolveTextureRegion(const RenderTexture *dst, uint32_t dstX, uint32_t dstY, const RenderTexture *src, const RenderRect *srcRect, RenderResolveMode) {
        const Deko3DTexture *dt = static_cast<const Deko3DTexture *>(dst);
        const Deko3DTexture *st = static_cast<const Deko3DTexture *>(src);
        if (!dt || !st || !dt->valid || !st->valid)
            return;
        const bool whole = dstX == 0 && dstY == 0 && dt->desc.width == st->desc.width && dt->desc.height == st->desc.height &&
                           (!srcRect || (srcRect->left == 0 && srcRect->top == 0 && uint32_t(srcRect->right) == st->desc.width &&
                                         uint32_t(srcRect->bottom) == st->desc.height));
        if (whole) {
            resolveTexture(dst, src);
            return;
        }
        // A region: the 2D engine's blit of the multisampled source (it averages the samples it covers).
        DkImageView dv = dt->defaultView();
        DkImageView sv = st->defaultView();
        const RenderRect r = srcRect ? *srcRect : RenderRect(0, 0, int32_t(st->desc.width), int32_t(st->desc.height));
        const DkImageRect srect = {uint32_t(r.left), uint32_t(r.top), 0, uint32_t(r.right - r.left), uint32_t(r.bottom - r.top), 1};
        const DkImageRect drect = {dstX, dstY, 0, srect.width, srect.height, 1};
        beforeWork();
        GetDeko3DStats().copyBlit.store(GetDeko3DStats().copyBlit.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);  // tw2de (2026-10-19)
        dkCmdBufBlitImage(cmd, &sv, &srect, &dv, &drect, DkBlitFlag_FilterLinear, 0);
        invalidateZcullAfterCopy(dt);
    }

    void Deko3DCommandList::buildBottomLevelAS(const RenderAccelerationStructure *, RenderBufferReference, const RenderBottomLevelASBuildInfo &) {}
    void Deko3DCommandList::buildTopLevelAS(const RenderAccelerationStructure *, RenderBufferReference, RenderBufferReference, const RenderTopLevelASBuildInfo &) {}
    void Deko3DCommandList::discardTexture(const RenderTexture *) {}
    void Deko3DCommandList::resetQueryPool(const RenderQueryPool *, uint32_t, uint32_t) {}

    void Deko3DCommandList::writeTimestamp(const RenderQueryPool *queryPool, uint32_t queryIndex) {
        const Deko3DQueryPool *pool = static_cast<const Deko3DQueryPool *>(queryPool);
        if (!pool || !pool->block || queryIndex >= pool->results.size())
            return;
        // The timestamp when the work before it has finished (bottom of the pipe), as Vulkan's.
        beforeWork();
        dkCmdBufReportCounter(cmd, DkCounter_Timestamp, dkMemBlockGetGpuAddr(pool->block) + uint64_t(queryIndex) * 16);
    }

    // TW2 (2026-11-12): the samples-passed counter (depth and stencil tests), for the game's occlusion queries.
    void Deko3DCommandList::writeSamplesPassed(const RenderQueryPool *queryPool, uint32_t queryIndex) {
        const Deko3DQueryPool *pool = static_cast<const Deko3DQueryPool *>(queryPool);
        if (!pool || !pool->block || queryIndex >= pool->results.size())
            return;
        beforeWork();
        dkCmdBufReportCounter(cmd, DkCounter_SamplesPassed, dkMemBlockGetGpuAddr(pool->block) + uint64_t(queryIndex) * 16);
    }

    const volatile uint64_t *Deko3DQueryReports(const RenderQueryPool *queryPool) {
        const Deko3DQueryPool *pool = static_cast<const Deko3DQueryPool *>(queryPool);
        return pool && pool->block ? static_cast<const volatile uint64_t *>(dkMemBlockGetCpuAddr(pool->block)) : nullptr;
    }

    void Deko3DCommandList::setBlendConstant(const float rgba[4]) {
        if (memcmp(blendConstant, rgba, sizeof(blendConstant)) == 0)
            return;
        memcpy(blendConstant, rgba, sizeof(blendConstant));
        dkCmdBufSetBlendConst(cmd, rgba[0], rgba[1], rgba[2], rgba[3]);
    }

    bool Deko3DBindMemExport(RenderCommandList *commandList, const RenderBuffer *buffer) {
        if (g_deko3dWritten.list && commandList == g_deko3dWritten.list) {
            g_deko3dWritten.to->memExport(buffer);
            return buffer != nullptr;
        }
        Deko3DCommandList *cl = static_cast<Deko3DCommandList *>(commandList);
        const Deko3DBuffer *b = static_cast<const Deko3DBuffer *>(buffer);
        if (!cl || !b || !b->block)
            return false;
        constexpr uint32_t slot = 14;
        const DkBufExtents e = {b->gpu, uint32_t(std::min<uint64_t>(b->desc.size, 0xFFFFF000u))};
        if (!(cl->graphicsSsboValid & (1u << slot)) || cl->graphicsSsbo[slot].addr != e.addr || cl->graphicsSsbo[slot].size != e.size) {
            cl->graphicsSsbo[slot] = e;
            cl->graphicsSsboValid |= 1u << slot;
            cl->ssboBoundStages[slot] = 0;
        }
        return true;
    }

    bool Deko3DBindFetchData(RenderCommandList *commandList, uint64_t address, uint32_t size) {
        if (g_deko3dWritten.list && commandList == g_deko3dWritten.list) {
            g_deko3dWritten.to->fetchData(address, size);
            return address != 0;
        }
        Deko3DCommandList *cl = static_cast<Deko3DCommandList *>(commandList);
        if (!cl || !address)
            return false;
        const DkBufExtents e = {address, std::max<uint32_t>(alignUp(std::min(size, 0xFFFFF000u), 16), 16)};
        if (!(cl->graphicsSsboValid & (1u << AddressWindowSlot)) || cl->graphicsSsbo[AddressWindowSlot].addr != e.addr ||
            cl->graphicsSsbo[AddressWindowSlot].size != e.size) {
            cl->graphicsSsbo[AddressWindowSlot] = e;
            cl->graphicsSsboValid |= 1u << AddressWindowSlot;
            cl->ssboBoundStages[AddressWindowSlot] = 0;
        }
        return true;
    }

    bool Deko3DBindStorage(RenderCommandList *commandList, uint32_t slot, uint64_t address, uint32_t size) {
        if (g_deko3dWritten.list && commandList == g_deko3dWritten.list) {
            g_deko3dWritten.to->storage(slot, address, size);
            return address != 0 && slot < 14;
        }
        Deko3DCommandList *cl = static_cast<Deko3DCommandList *>(commandList);
        if (!cl || !address || slot >= 14)
            return false;
        const DkBufExtents e = {address, std::max<uint32_t>(alignUp(size, 16), 16)};
        if (!(cl->graphicsSsboValid & (1u << slot)) || cl->graphicsSsbo[slot].addr != e.addr || cl->graphicsSsbo[slot].size != e.size) {
            cl->graphicsSsbo[slot] = e;
            cl->graphicsSsboValid |= 1u << slot;
            cl->ssboBoundStages[slot] = 0;
        }
        return true;
    }

    bool Deko3DBindUniform(RenderCommandList *commandList, uint32_t slot, uint64_t address, uint32_t size) {
        if (g_deko3dWritten.list && commandList == g_deko3dWritten.list) {
            g_deko3dWritten.to->uniform(slot, address, size);
            return address != 0 && slot < 16;
        }
        Deko3DCommandList *cl = static_cast<Deko3DCommandList *>(commandList);
        if (!cl || !address || slot >= 16)
            return false;
        const DkBufExtents e = {address, size};
        if (!(cl->graphicsUboValid & (1u << slot)) || cl->graphicsUbo[slot].addr != e.addr || cl->graphicsUbo[slot].size != e.size) {
            cl->graphicsUbo[slot] = e;
            cl->graphicsUboValid |= 1u << slot;
            cl->uboBoundStages[slot] = 0;
            cl->drawnPipeline = nullptr;  // tw2de (2026-12-29)
        }
        return true;
    }

    bool Deko3DDispatchRaw(RenderCommandList *commandList, const RenderPipeline *computePipeline, const Deko3DRawBinds &b,
                           uint32_t x, uint32_t y, uint32_t z) {
        if (g_deko3dWritten.list && commandList == g_deko3dWritten.list) {
            g_deko3dWritten.to->dispatchRaw(computePipeline, b, x, y, z);
            return true;
        }
        Deko3DCommandList *cl = static_cast<Deko3DCommandList *>(commandList);
        const Deko3DPipeline *base = static_cast<const Deko3DPipeline *>(computePipeline);
        if (!cl || !base || base->type != Deko3DPipeline::Type::Compute)
            return false;
        const Deko3DComputePipeline *p = static_cast<const Deko3DComputePipeline *>(base);
        if (!p->valid || b.uboCount > 14 || b.textureCount > 32 || b.imageCount > 8 || b.ssboCount > 8)
            return false;
        cl->setPipeline(computePipeline);
        cl->flushDescriptorInvalidate();
        if (b.uboCount) {
            DkBufExtents e[14];
            for (uint32_t i = 0; i < b.uboCount; i++)
                e[i] = {b.uboAddress[i], (b.uboSize[i] + DK_UNIFORM_BUF_ALIGNMENT - 1) & ~uint32_t(DK_UNIFORM_BUF_ALIGNMENT - 1)};
            dkCmdBufBindUniformBuffers(cl->cmd, DkStage_Compute, 0, e, b.uboCount);
        }
        if (b.textureCount)
            dkCmdBufBindTextures(cl->cmd, DkStage_Compute, 0, b.textures, b.textureCount);
        if (b.imageCount)
            dkCmdBufBindImages(cl->cmd, DkStage_Compute, 0, b.images, b.imageCount);
        if (b.ssboCount) {
            DkBufExtents e[8];
            for (uint32_t i = 0; i < b.ssboCount; i++)
                e[i] = {b.ssboAddress[i], std::max<uint32_t>(alignUp(b.ssboSize[i], 16), 16)};
            dkCmdBufBindStorageBuffers(cl->cmd, DkStage_Compute, 0, e, b.ssboCount);
        }
        // plume's own compute bindings again at its next dispatch (these replaced some of them).
        cl->computeUboDirty = cl->computeSsboDirty = true;
        cl->beforeWork();
        dkCmdBufDispatchCompute(cl->cmd, x ? x : 1, y ? y : 1, z ? z : 1);
        return true;
    }

    void Deko3DComputeBarrier(RenderCommandList *commandList, bool light) {
        if (g_deko3dWritten.list && commandList == g_deko3dWritten.list) {
            g_deko3dWritten.to->computeBarrier(light);
            return;
        }
        Deko3DCommandList *cl = static_cast<Deko3DCommandList *>(commandList);
        // DkBarrier_Full: the only barrier that waits for compute jobs (Primitives waits for draws only; with it the FSR 3
        // passes read the previous pass's images before all of its groups had written them: 8x8 blocks of stale texels
        // in bands that moved every frame, 2026-11-06).
        // tw2de (2026-11-07): that finding was made while devkitPro's uam miscompiled the FSR passes (constants read
        // as 0 in some half-warps, 8x2-pixel blocks of wrong texels that moved every frame: app/thirdparty/uam/source/
        // main.cpp), so the light barrier is tried again (NVN's ORDER_PRIMITIVES, as xc1fsr has, does order dispatches).
        if (cl)
            cl->emitBarrier(light ? DkBarrier_Primitives : DkBarrier_Full,
                            light ? (DkInvalidateFlags_Image | DkInvalidateFlags_Shader) : DkInvalidateFlags_Image);
    }

    void Deko3DCopySharedWords(RenderCommandList *commandList, const void *cpu, uint32_t size) {
        constexpr uint32_t kMost = 4096;
        Deko3DCommandList *cl = static_cast<Deko3DCommandList *>(commandList);
        if (!cl->sharedCopy)
            cl->sharedCopy = std::make_unique<uint8_t[]>(kMost);
        size = std::min(size, kMost);
        memcpy(cl->sharedCopy.get(), cpu, size);
        cl->sharedWords = cl->sharedCopy.get();
        cl->sharedWordsSize = size;
    }

    bool Deko3DSetExtraWriteMask(RenderCommandList *commandList, uint32_t mask) {
        if (g_deko3dWritten.list && commandList == g_deko3dWritten.list) {
            g_deko3dWritten.to->extraWriteMask(mask);
            return true;
        }
        Deko3DCommandList *cl = static_cast<Deko3DCommandList *>(commandList);
        if (!cl)
            return false;
        if (cl->extraWriteMask == mask)
            return true;
        cl->extraWriteMask = mask;
        // The bound pipeline's colour write state with the new extra targets now (setPipeline binds state only when the
        // pipeline changes); the next pipeline with other state binds its own with them (its group is unknown).
        cl->boundGroups[3] = 0;
        if (const Deko3DGraphicsPipeline *p = cl->graphicsPipeline; p && p->valid) {
            DkColorWriteState w = p->colorWrite;
            for (uint32_t i = p->blendCount; i < 8; i++)
                dkColorWriteStateSetMask(&w, i, (mask >> (4 * i)) & 0xF);
            dkCmdBufBindColorWriteState(cl->cmd, &w);
        }
        return true;
    }

    bool Deko3DPushUniform(RenderCommandList *commandList, uint64_t address, uint32_t uboSize, uint32_t offset,
                           const void *data, uint32_t size) {
        if (g_deko3dWritten.list && commandList == g_deko3dWritten.list) {
            g_deko3dWritten.to->pushUniform(address, uboSize, offset, data, size);
            return true;
        }
        Deko3DCommandList *cl = static_cast<Deko3DCommandList *>(commandList);
        if (!cl || !address || !size || offset + size > uboSize)
            return false;
        // tw2de (2026-10-21): deko3d takes the buffer's size in units of DK_UNIFORM_BUF_ALIGNMENT (256 bytes); the
        // renderer's are not (the float constants 4112 bytes, the shared ones 1360), which the debug library reports
        // (maxwell/gpu_base.cpp: "misaligned size: uboSize") and the release one turns into a GPU fault (the first
        // present after it failed). The callers' buffers are laid out 256 bytes apart (draw.cpp kPushedFloatStride),
        // so the rounded size stays in them.
        uboSize = alignUp(uboSize, uint32_t(DK_UNIFORM_BUF_ALIGNMENT));
        if (cl->sharedCopy && cl->sharedWords == cl->sharedCopy.get() && address == cl->graphicsUbo[2].addr && offset + size <= cl->sharedWordsSize)
            memcpy(cl->sharedCopy.get() + offset, data, size);  // tw2de (2026-12-29)
        // Pipelined: the draws recorded before it read the old values (as setGraphicsPushConstants' updates). In pieces
        // of at most 1 KB: Ryujinx stages one update packet in a 512-word buffer and throws on a longer one (emulator
        // run 60: "Destination is too short" in ConstantBufferUpdater.Update, the GPU thread gone); the console takes
        // either, and consecutive pieces cost a few command words each.
        constexpr uint32_t kPiece = 1024;
        const uint8_t *bytes = static_cast<const uint8_t *>(data);
        for (uint32_t done = 0; done < size;) {
            const uint32_t n = std::min(kPiece, size - done);
            dkCmdBufPushConstants(cl->cmd, address, uboSize, offset + done, alignUp(n, 4), bytes + done);
            done += n;
        }
        return true;
    }

    bool Deko3DSetSharedWords(RenderCommandList *commandList, const void *cpu, uint32_t size) {
        if (g_deko3dWritten.list && commandList == g_deko3dWritten.list) {
            g_deko3dWritten.to->sharedWords(cpu, size);
            return true;
        }
        Deko3DCommandList *cl = static_cast<Deko3DCommandList *>(commandList);
        if (!cl)
            return false;
        cl->sharedWords = static_cast<const uint8_t *>(cpu);
        cl->sharedWordsSize = size;
        if (!cpu)
            cl->sharedCpu = nullptr;  // looked up again where the bound buffer is
        return true;
    }

    bool Deko3DSetBlendConstant(RenderCommandList *commandList, const float rgba[4]) {
        if (g_deko3dWritten.list && commandList == g_deko3dWritten.list) {
            g_deko3dWritten.to->blendConstant(rgba);
            return true;
        }
        if (!commandList)
            return false;
        static_cast<Deko3DCommandList *>(commandList)->setBlendConstant(rgba);
        return true;
    }

    // ---- Deko3DCommandQueue

    // A GPU self-test of the frame capture's path (debug builds): a render target cleared to a known colour, copied to a
    // buffer by the copy engine, read back by the CPU; with and without hardware compression. Logs the first pixel.
    static void readbackSelfTest(Deko3DDevice *device) {
        DkCmdBufMaker cm;
        dkCmdBufMakerDefaults(&cm, device->dk);
        DkCmdBuf cmd = dkCmdBufCreate(&cm);
        DkMemBlock cmdMem = device->makeBlock(64u << 10, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, "self-test commands");
        DkMemBlock out = device->makeBlock(64u << 10, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, "self-test readback");
        for (int compressed = 0; compressed < 2; compressed++) {
            DkImageLayoutMaker m;
            dkImageLayoutMakerDefaults(&m, device->dk);
            m.flags = DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine | (compressed ? DkImageFlags_HwCompression : 0);
            m.format = DkImageFormat_RGBA8_Unorm;
            m.dimensions[0] = 64;
            m.dimensions[1] = 64;
            DkImageLayout layout;
            dkImageLayoutInitialize(&layout, &m);
            const uint32_t size = uint32_t(dkImageLayoutGetSize(&layout));
            DkMemBlock imgMem = device->makeBlock(alignUp(size, 1u << 16), DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "self-test image");
            DkImage image;
            dkImageInitialize(&image, &layout, imgMem, 0);
            memset(dkMemBlockGetCpuAddr(out), 0x11, 64 * 64 * 4);
            dkCmdBufClear(cmd);
            dkCmdBufAddMemory(cmd, cmdMem, 0, 64u << 10);
            DkImageView view;
            dkImageViewDefaults(&view, &image);
            dkCmdBufBindRenderTarget(cmd, &view, nullptr);
            const DkScissor all = {0, 0, 64, 64};
            dkCmdBufSetScissors(cmd, 0, &all, 1);
            dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.25f, 0.5f, 0.75f, 1.0f);
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
            const DkImageRect rect = {0, 0, 0, 64, 64, 1};
            const DkCopyBuf dst = {dkMemBlockGetGpuAddr(out), 64 * 4, 64 * 64 * 4};
            GetDeko3DStats().copyReadback.store(GetDeko3DStats().copyReadback.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);  // tw2de (2026-10-19)
            dkCmdBufCopyImageToBuffer(cmd, &view, &rect, &dst, 0);
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_L2Cache);
            DkFence fence{};
            dkCmdBufSignalFence(cmd, &fence, true);
            dkQueueSubmitCommands(device->queue, dkCmdBufFinishList(cmd));
            dkQueueFlush(device->queue);
            const DkResult r = dkFenceWait(&fence, 2'000'000'000ll);
            const uint8_t *px = static_cast<const uint8_t *>(dkMemBlockGetCpuAddr(out));
            logf("self-test (%s render target): clear (0.25, 0.5, 0.75, 1) read back as %u %u %u %u (expected 64 128 191 255; "
                 "fence %d)", compressed ? "compressed" : "plain", px[0], px[1], px[2], px[3], int(r));
            dkQueueWaitIdle(device->queue);
            device->destroyBlock(imgMem);
        }
        dkCmdBufDestroy(cmd);
        device->destroyBlock(cmdMem);
        device->destroyBlock(out);
    }

    Deko3DCommandQueue::Deko3DCommandQueue(Deko3DDevice *device, RenderCommandListType type) : device(device), type(type) {
#if defined(PLUME_DEKO3D_GUARDS)
        readbackSelfTest(device);
#endif
    }

    std::unique_ptr<RenderCommandList> Deko3DCommandQueue::createCommandList() {
        return std::make_unique<Deko3DCommandList>(this);
    }

    std::unique_ptr<RenderSwapChain> Deko3DCommandQueue::createSwapChain(const RenderSwapChainDesc &desc) {
        auto swapchain = std::make_unique<Deko3DSwapChain>(this, desc);
        return swapchain;
    }

    void Deko3DCommandQueue::executeCommandLists(const RenderCommandList **commandLists, uint32_t count, RenderCommandSemaphore **, uint32_t, RenderCommandSemaphore **, uint32_t, RenderCommandFence *signalFence) {
        // One queue: its order already serialises what semaphores order in Vulkan (acquires and presents are queue
        // operations in deko3d).
        checkQueue(device, "before a submission", true);  // tw2de (2026-10-27)
        for (uint32_t i = 0; i < count; i++) {
            const Deko3DCommandList *cl = static_cast<const Deko3DCommandList *>(commandLists[i]);
            if (cl && cl->list) {
                dkQueueSubmitCommands(device->queue, cl->list);
                checkQueue(device, "after a command list was submitted");
            }
        }
        if (signalFence) {
            Deko3DCommandFence *f = static_cast<Deko3DCommandFence *>(signalFence);
            // flush: the GPU's caches are written out before the fence signals, so the CPU reads what the GPU wrote
            // (readbacks, timestamps) once it has waited for it.
            dkQueueSignalFence(device->queue, &f->fence, true);
            f->pending = true;
        }
        device->noteSubmission();
        checkQueue(device, "before a flush");
        dkQueueFlush(device->queue);
        checkQueue(device, "after a flush");
        device->checkGuards();
        device->collectRetired();
    }

    void Deko3DCommandQueue::waitForCommandFence(RenderCommandFence *fence) {
        Deko3DCommandFence *f = static_cast<Deko3DCommandFence *>(fence);
        if (!f || !f->pending)
            return;
        // Until it signals, or the queue has failed: memory the submission uses (command memory with its compute
        // launch descriptors, uploads) is reused once this returns, so giving up on a late fence made the GPU run
        // garbage (Ryujinx run 16: shaders decoded from data, then a lost device). Logged at 2, 4, 8, 16 ... s.
        for (int waited = 1;; waited++) {
            const DkResult r = dkFenceWait(&f->fence, 2'000'000'000ll);
            if (r == DkResult_Success)
                break;
            const bool failed = dkQueueIsInErrorState(device->queue);
            if (failed || (waited & (waited - 1)) == 0)
                logf("a fence has not signalled after %d s (result %d)%s", waited * 2, int(r),
                     failed ? "; the queue is in an error state: not waited for" : "");
            if (failed) {
                checkQueue(device, "while waiting for a fence");  // tw2de (2026-10-27): logs why, then stops
                break;
            }
        }
        f->pending = false;
    }

    // ---- Deko3DSwapChain

    }  // namespace plume
    extern "C" void RexSwitchPerfPresentQuiesce(NWindow *nw);  // sdk/src/ui/switch_perf.cpp
    namespace plume {

    Deko3DSwapChain::Deko3DSwapChain(Deko3DCommandQueue *queue, const RenderSwapChainDesc &desc) : queue(queue), device(queue->device), desc(desc) {
        resize();
    }

    Deko3DSwapChain::~Deko3DSwapChain() { destroy(); }

    void Deko3DSwapChain::destroy() {
        if (!swapchain)
            return;
        dkQueueWaitIdle(device->queue);
        // TW2 (2026-11-13, tw2de_async_present): the buffer dequeued ahead goes back first (libnx does not
        // release the window's buffers while one is dequeued).
        RexSwitchPerfPresentQuiesce(desc.renderWindow ? desc.renderWindow : nwindowGetDefault());
        dkSwapchainDestroy(swapchain);
        swapchain = nullptr;
        textures.clear();
        for (DkMemBlock b : blocks)
            device->destroyBlock(b);
        blocks.clear();
    }

    bool Deko3DSwapChain::resize() {
        // The window's size, read before the old swapchain lets go of the window (afterwards it reads 1x1: the first
        // emulator runs). An implausible size keeps the current one (1280x720 at first); the same size keeps the
        // swapchain.
        uint32_t w = 0, h = 0;
        NWindow *window = desc.renderWindow ? desc.renderWindow : nwindowGetDefault();
        if (wantWidth && wantHeight) {
            w = wantWidth;
            h = wantHeight;
        } else if (nwindowGetDimensions(window, &w, &h) != 0 || w < 64 || h < 64) {
            w = width ? width : 1280;
            h = height ? height : 720;
        }
        if (swapchain && w == width && h == height)
            return true;
        destroy();
        if (wantWidth && wantHeight) {
            // tw2de (2026-11-07): the window at the images' size (its crop: what the layer shows), set while no
            // swapchain holds it.
            const Result rc = nwindowSetDimensions(window, w, h);
            logf("swapchain: window set to %ux%u (rc 0x%x)", w, h, unsigned(rc));
        }
        width = w;
        height = h;
        DkImageFormat format = toDkFormat(desc.format);
        if (format == DkImageFormat_None)
            format = DkImageFormat_RGBA8_Unorm;
        const uint32_t count = std::max<uint32_t>(desc.textureCount, 2);
        std::vector<const DkImage *> images;
        for (uint32_t i = 0; i < count; i++) {
            auto t = std::make_unique<Deko3DTexture>(device);
            t->desc = RenderTextureDesc::ColorTarget(w, h, desc.format);
            t->format = format;
            t->type = DkImageType_2D;
            t->ownsMemory = false;
            DkImageLayoutMaker m;
            dkImageLayoutMakerDefaults(&m, device->dk);
            // 2026-12-28, from mf2_nx: no DkImageFlags_HwCompression, or deko3d decompresses each image at its present (a GPU
            // pass over the whole image, in no timestamp).
            m.flags = DkImageFlags_UsageRender | DkImageFlags_UsagePresent | DkImageFlags_Usage2DEngine;
            m.format = format;
            m.dimensions[0] = w;
            m.dimensions[1] = h;
            dkImageLayoutInitialize(&t->layout, &m);
            const uint32_t size = uint32_t(dkImageLayoutGetSize(&t->layout));
            const uint32_t align = dkImageLayoutGetAlignment(&t->layout);
            DkMemBlock block = device->makeBlock(alignUp(size, std::max<uint32_t>(align, DK_MEMBLOCK_ALIGNMENT)), DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "swapchain image");
            blocks.push_back(block);
            dkImageInitialize(&t->image, &t->layout, block, 0);
            t->valid = true;
            images.push_back(&t->image);
            textures.push_back(std::move(t));
        }
        DkSwapchainMaker sm;
        dkSwapchainMakerDefaults(&sm, device->dk, window, images.data(), count);
        swapchain = dkSwapchainCreate(&sm);
        if (!swapchain) {
            logf("dkSwapchainCreate failed");
            return false;
        }
        dkSwapchainSetSwapInterval(swapchain, vsync ? interval : 0);
        logf("swapchain: %u images of %ux%u (format %d), swap interval %u", count, w, h, int(format), vsync ? interval : 0u);
        return true;
    }

    bool Deko3DSwapChain::needsResize() const { return swapchain == nullptr; }

    void Deko3DSetSwapChainSize(RenderSwapChain *swapChain, uint32_t width, uint32_t height) {
        auto *sc = static_cast<Deko3DSwapChain *>(swapChain);
        sc->wantWidth = width;
        sc->wantHeight = height;
    }

    void Deko3DSwapChain::setVsyncEnabled(bool vsyncEnabled) {
        vsync = vsyncEnabled;
        if (swapchain)
            dkSwapchainSetSwapInterval(swapchain, vsync ? interval : 0);
    }

    // tw2de (2026-10-25): the boot menu's frame interval (1-4 refreshes an image), and 1 while a movie plays.
    void Deko3DSwapChain::setSwapInterval(uint32_t newInterval) {
        if (newInterval == 0) {
            setVsyncEnabled(false);
            return;
        }
        interval = std::min<uint32_t>(newInterval, 4);
        vsync = true;
        if (swapchain)
            dkSwapchainSetSwapInterval(swapchain, interval);
    }

    RenderTexture *Deko3DSwapChain::getTexture(uint32_t textureIndex) {
        return textureIndex < textures.size() ? textures[textureIndex].get() : nullptr;
    }

    bool Deko3DSwapChain::acquireTexture(RenderCommandSemaphore *, uint32_t *textureIndex) {
        if (!swapchain)
            return false;
        // A queue operation: the queue waits for the image before the commands submitted after this.
        const int slot = dkQueueAcquireImage(device->queue, swapchain);
        if (slot < 0)
            return false;
        *textureIndex = uint32_t(slot);
        return true;
    }

    bool Deko3DSwapChain::present(uint32_t textureIndex, RenderCommandSemaphore **, uint32_t) {
        if (!swapchain)
            return false;
        // tw2de (2026-10-21): a queue in an error state (a GPU fault in work submitted before) makes the present
        // raise an error, which aborts the process with nothing said: logged once, and the present skipped.
        if (dkQueueIsInErrorState(device->queue)) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                logf("present: the queue is in an error state (the GPU faulted on work submitted before this frame); "
                     "presents are skipped");
            }
            return false;
        }
        static uint32_t presents = 0;
        if (presents < 3)
            logf("present %u: image %u", presents, textureIndex);
        presents++;
        dkQueuePresentImage(device->queue, swapchain, int(textureIndex));
        return true;
    }

    void Deko3DSwapChain::wait() {}
};
