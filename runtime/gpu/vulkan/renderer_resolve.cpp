#include <sys/resource.h>
#include <string>
#include "../../crash.h"
#include <array>
#include <map>
#include <chrono>
#include <unordered_map>
#include <cstring>
#include <atomic>
#include "../../kernel/kernel.h"
#include "../../guest_memory.h"
#include <unordered_set>
// Resolves: EDRAM copied out to a texture the title reads back, or the
// finished frame copied out for the window.
#include "renderer_state.h"
#include <sys/stat.h>
#include "display_table.h"
#include "presenter.h"
#include "texture_cache.h"
#include "texture_formats.h"
#include "../internal.h"
#include "../texture.h"
#include "../gpu.h"
#include "../../log.h"
#include "../../telemetry.h"
#include "../../env.h"
#include "../../match_state.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <unistd.h>
#ifdef PES17_ANDROID
#include "../../android/android.h"
#endif

#ifdef PES17_HAVE_VULKAN

namespace vk::renderer::detail
{
    // A resolve is a copy in the command stream and nothing more, so it does
    // not end the submission: a frame is submitted once, when it is presented.
    // Ending one at every resolve spent a frame slot on each -- six a frame --
    // so the three slots held half a frame between them, and the CPU waited for
    // the GPU to draw the world while the GPU waited for the CPU to record the
    // next one. A slot is submitted at three-quarters of its arena share, leaving
    // a quarter for draws recorded before the next resolve boundary.
    bool SubmitIfFilling()
    {
        // Keep a quarter of the slot in reserve for draws recorded before the
        // next resolve boundary. The large MP burst measured about 87 MiB and
        // fits in a 128 MiB slot; the old half-full watermark split it early.
        const uint32_t watermark = uint32_t((uint64_t(g.arenaSlotBytes) * 3) / 4);
        return g.arenaUsed <= watermark || Submit();
    }

    // The copy this frame's resolves write and this frame's draws read. The
    // first resolve of a frame moves on to the next one; the rest of the frame
    // -- the second shadow cascade, the draws that sample it -- get that same
    // one back.
    Resolved& ResolveCopyFor(uint32_t destination)
    {
        ResolveRing& ring = g.resolvedTo[destination];
        if (ring.frame != g.frames)
        {
            ring.frame = g.frames;
            ring.newest = (ring.newest + 1) % kFrameSlots;
        }
        return ring.copies[ring.newest];
    }

    bool MakeResolveImage(Resolved& into, uint32_t width, uint32_t height,
                          VkFormat format, bool depth = false, bool exact = false, float scale = 1.0f)
    {
        // A copy is drawn at its source surface's scale (the scene scale for a
        // full-frame one), and a different scale is a different image.
        if (into.image && into.scale != scale) exact = true;
        // Grow only within a frame: the second shadow cascade lands inside the
        // surface the first one made, and must not throw the first away.
        //
        // But the first resolve of a frame into this copy (`exact`) sizes it to
        // the surface exactly. The fetch normalises its coordinates over the
        // image, so an image wider than the surface stretches what it holds.
        const bool fits = exact ? into.width == width && into.height == height
                                : into.width >= width && into.height >= height;
        if (into.image && fits && into.format == format && into.depth == depth && into.scale == scale)
            return true;
        if (!exact && into.image && into.format == format && into.depth == depth && into.scale == scale)
        {
            width = std::max(width, into.width);
            height = std::max(height, into.height);
        }
        // Rare -- a resolve destination that has to grow -- and both a submitted
        // slot and the buffer being recorded may still name the image being
        // replaced.
        if (into.image) RetireBeforeDestroy();
        // The texture cache has built sets on these views. Its own check -- the
        // view behind an id changed -- misses a replacement that gets the old
        // handle back, and a set on the freed image is a texture read of unbacked
        // memory: the TCP page faults that hung the GPU in play and under capture.
        if (into.image) vk::textures::ForgetSets();
        if (into.view) vkDestroyImageView(g.device, into.view, nullptr);
        if (into.gammaView) vkDestroyImageView(g.device, into.gammaView, nullptr);
        if (into.image) vkDestroyImage(g.device, into.image, nullptr);
        if (into.memory) vkFreeMemory(g.device, into.memory, nullptr);
        into = Resolved{};
        g.resolveImagesMade++;

        VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = format;
        info.extent = { HostOf(width, scale), HostOf(height, scale), 1 };
        info.mipLevels = 1;
        info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        // Two views of one image, so the format has to be allowed to differ from
        // the one the image was made with. The list is what lets a driver keep
        // the compression it would otherwise give up for a mutable image.
        const VkFormat srgb = depth ? VK_FORMAT_UNDEFINED
                                    : VkFormat(vk::formats::SrgbFormatFor(format));
        const VkFormat both[2] = { format, srgb };
        VkImageFormatListCreateInfo list{ VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO };
        list.viewFormatCount = 2;
        list.pViewFormats = both;
        if (srgb != VK_FORMAT_UNDEFINED)
        {
            info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            info.pNext = &list;
        }
        if (vkCreateImage(g.device, &info, nullptr, &into.image) != VK_SUCCESS) return false;

        VkMemoryRequirements needs{};
        vkGetImageMemoryRequirements(g.device, into.image, &needs);
        const uint32_t type = FindMemory(needs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (type == UINT32_MAX) return false;
        VkMemoryAllocateInfo allocate{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        allocate.allocationSize = needs.size;
        allocate.memoryTypeIndex = type;
        if (vkAllocateMemory(g.device, &allocate, nullptr, &into.memory) != VK_SUCCESS) return false;
        vkBindImageMemory(g.device, into.image, into.memory, 0);

        VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view.image = into.image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = format;
        // Depth only: a view carrying stencil as well cannot be sampled.
        view.subresourceRange = { VkImageAspectFlags(depth ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                           : VK_IMAGE_ASPECT_COLOR_BIT),
                                  0, 1, 0, 1 };
        if (vkCreateImageView(g.device, &view, nullptr, &into.view) != VK_SUCCESS) return false;
        if (srgb != VK_FORMAT_UNDEFINED)
        {
            view.format = srgb;
            if (vkCreateImageView(g.device, &view, nullptr, &into.gammaView) != VK_SUCCESS)
                into.gammaView = VK_NULL_HANDLE;
        }
        into.format = format;
        into.width = width;
        into.height = height;
        into.scale = scale;
        into.depth = depth;
        LOGI("renderer: %ux%u image for a %s resolve destination", HostOf(width, scale),
             HostOf(height, scale),
             depth ? "depth" : "colour");
        return true;
    }
}

using namespace vk::renderer::detail;

namespace vk::renderer::detail
{
    // Resolves written back to guest memory (the kits, the crowd's colour atlas, the players'
    // name and number textures), without a wait each. Every one used to submit the frame, wait
    // for the GPU to finish it and read the image back on the spot, so the GPU stood idle while
    // the consumer recorded and the consumer while the GPU drew. Now the copy out is queued in
    // the frame, into a buffer the CPU can read, and the frame so far is submitted at once, so
    // the GPU is at work on it while the consumer carries on. It lands in guest memory when the
    // title could next look -- an end-of-pipe write, an interrupt, the swap
    // (vk::renderer::PublishWriteBacks) -- and only that submission is waited for.
    struct Staging
    {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        const uint8_t* mapped = nullptr;
        VkDeviceSize bytes = 0;
    };

    struct PendingWriteBack
    {
        Staging staging;
        Resolved* copy = nullptr;      // marked written back if it is still this resolve
        VkImage image = VK_NULL_HANDLE;
        uint64_t writtenFrame = 0, frame = 0;
        uint64_t serial = 0;           // the submission its copy is in
        uint32_t destination = 0, va = 0, destX = 0, destY = 0, width = 0, height = 0;
        uint32_t imageWidth = 0, imageHeight = 0, pitchBlocks = 0, pitch = 0, endian = 0;
        // The pixels the copy actually takes: the image is HostOf(width, scale),
        // which at a 2x frame is larger than the guest surface the write lands in.
        uint32_t hostWidth = 0, hostHeight = 0;
        bool swap = false;
        std::chrono::steady_clock::time_point queued;
    };

    std::vector<PendingWriteBack> g_pendingWriteBacks;
    std::vector<Staging> g_spareStaging;
    constexpr size_t kMostPendingWriteBacks = 48;   // each holds a buffer
    constexpr size_t kMostSpareStaging = 32;

    bool TakeStaging(VkDeviceSize bytes, Staging& out)
    {
        // The smallest spare one that fits.
        size_t best = g_spareStaging.size();
        for (size_t i = 0; i < g_spareStaging.size(); i++)
            if (g_spareStaging[i].bytes >= bytes &&
                (best == g_spareStaging.size() || g_spareStaging[i].bytes < g_spareStaging[best].bytes))
                best = i;
        if (best != g_spareStaging.size())
        {
            out = g_spareStaging[best];
            g_spareStaging.erase(g_spareStaging.begin() + std::ptrdiff_t(best));
            return true;
        }
        VkBufferCreateInfo info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        info.size = bytes;
        info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vkCreateBuffer(g.device, &info, nullptr, &out.buffer) != VK_SUCCESS) return false;
        VkMemoryRequirements needs{};
        vkGetBufferMemoryRequirements(g.device, out.buffer, &needs);
        // Cached if the device has it: the CPU reads every byte back. Uncached memory (what
        // HOST_COHERENT alone gives on Mali) made the copy into guest memory 63% of the ring
        // consumer's time in the match intro on the POCO X7 Pro, where the title composes the
        // players' textures one by one and waits for each to land.
        constexpr VkMemoryPropertyFlags visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        constexpr VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        constexpr VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t type = FindMemory(needs.memoryTypeBits, visible | cached | coherent);
        static bool told = false;
        if (!told)
        {
            told = true;
            LOGI("resolve: write-backs read through %s memory", type == UINT32_MAX ? "uncached" : "cached");
        }
        if (type == UINT32_MAX) type = FindMemory(needs.memoryTypeBits, visible | coherent);
        VkMemoryAllocateInfo allocate{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        allocate.allocationSize = needs.size;
        allocate.memoryTypeIndex = type;
        void* mapped = nullptr;
        if (type == UINT32_MAX || vkAllocateMemory(g.device, &allocate, nullptr, &out.memory) != VK_SUCCESS ||
            vkBindBufferMemory(g.device, out.buffer, out.memory, 0) != VK_SUCCESS ||
            vkMapMemory(g.device, out.memory, 0, bytes, 0, &mapped) != VK_SUCCESS)
        {
            if (out.memory) vkFreeMemory(g.device, out.memory, nullptr);
            vkDestroyBuffer(g.device, out.buffer, nullptr);
            out = {};
            return false;
        }
        out.mapped = static_cast<const uint8_t*>(mapped);
        out.bytes = bytes;
        return true;
    }

    void GiveBackStaging(const Staging& staging)
    {
        if (g_spareStaging.size() < kMostSpareStaging) { g_spareStaging.push_back(staging); return; }
        vkUnmapMemory(g.device, staging.memory);
        vkDestroyBuffer(g.device, staging.buffer, nullptr);
        vkFreeMemory(g.device, staging.memory, nullptr);
    }

    // The last composition average per destination, kept for the hunt's fetch
    // readback (renderer_draw.cpp): a load composes a few dozen kits, and the
    // map stops growing after a hundred and twenty-eight destinations.
    namespace
    {
        constexpr size_t kMostComposeAverages = 128;
        std::unordered_map<uint32_t, std::array<uint8_t, 3>> g_composeAverages;
    }

    void NoteComposeAverage(uint32_t destination, const uint8_t rgb[3])
    {
        if (g_composeAverages.size() >= kMostComposeAverages &&
            g_composeAverages.find(destination) == g_composeAverages.end())
            return;
        g_composeAverages[destination] = { rgb[0], rgb[1], rgb[2] };
    }

    bool ComposeAverage(uint32_t destination, uint8_t rgb[3])
    {
        const auto found = g_composeAverages.find(destination);
        if (found == g_composeAverages.end()) return false;
        for (int c = 0; c < 3; c++) rgb[c] = found->second[c];
        return true;
    }

    // PES17_FETCH_HUNT, read once. env::Flag and not diag::Flag: the release APK
    // the hunt runs on builds with diagnostics off, where diag::Flag is a
    // constant false. The same cached answer FetchHunt() (renderer_draw.cpp)
    // reads, kept here so the kit lines below do not depend on that file.
    bool KitWriteBackHunt()
    {
        static const bool on = env::Flag("PES17_FETCH_HUNT");
        return on;
    }

    // The kit write-back hunt: six hundred lines is more than a match's kits and
    // its rematches, and a screen effect that resolves every frame must not fill
    // the file the hunt reads. Nothing is counted once the cap is reached.
    namespace
    {
        constexpr uint32_t kMostKitWriteBackLines = 600;
        constexpr size_t kMostKitGuestAddresses = 64;
        uint32_t g_kitWriteBackLines = 0;
        bool g_kitWriteBackCapped = false;
        // Addresses whose guest read-back has been told: one line each.
        std::unordered_set<uint32_t> g_kitGuestTold;
    }

    // Straight to the log. LOGI goes through the repeat table, which counts two
    // lines that differ only in their numbers as one kind -- and every kit
    // address prints the same shape, so the address being hunted could be the
    // one that was only counted. The same contract as HuntLog in renderer_draw.cpp.
    void RawKitLine(const char* format, va_list arguments)
    {
        char text[384];
        const int length = std::vsnprintf(text, sizeof text, format, arguments);
        if (length <= 0) return;
        std::string line("[i] ");
        line.append(text, std::min<size_t>(size_t(length), sizeof text - 1));
        pes17log::RawLine('i', line.c_str());
    }

    void KitLog(const char* format, ...)
    {
        va_list arguments;
        va_start(arguments, format);
        RawKitLine(format, arguments);
        va_end(arguments);
    }

    // The kit copy hunt: every write-back decision for a 256x256 destination.
    // The kit write-back lines only print the copies that were queued, so a
    // destination the cap left out -- whose guest memory therefore stays zero
    // and whose fetch uploads zeros -- said nothing at all. Four hundred lines
    // is more than a load's kits and its rematches.
    namespace
    {
        constexpr uint32_t kMostKitCopyLines = 400;
        uint32_t g_kitCopyLines = 0;
    }

    void KitCopyLog(const char* format, ...)
    {
        if (g_kitCopyLines >= kMostKitCopyLines) return;
        va_list arguments;
        va_start(arguments, format);
        RawKitLine(format, arguments);
        va_end(arguments);
        if (++g_kitCopyLines == kMostKitCopyLines)
            KitLog("kitcopy capped at %u lines", kMostKitCopyLines);
    }

    // kit_nocap's own guard, in place of the per-frame cap: one destination is
    // written back two hundred times, then its resolves stay on the GPU as
    // before. The address is named once, so a hunt sees which one stopped.
    namespace
    {
        constexpr uint32_t kMostKitAddressWriteBacks = 200;
        std::unordered_map<uint32_t, uint32_t> g_kitAddressWriteBacks;
        std::unordered_set<uint32_t> g_kitAddressCappedTold;
    }

    bool KitAddressCapped(uint32_t destination)
    {
        const auto found = g_kitAddressWriteBacks.find(destination);
        if (found == g_kitAddressWriteBacks.end() || found->second < kMostKitAddressWriteBacks)
            return false;
        if (g_kitAddressCappedTold.insert(destination).second)
            KitLog("kitskip %08X capped at %u", destination, kMostKitAddressWriteBacks);
        return true;
    }

    void NoteKitAddressWritten(uint32_t destination) { g_kitAddressWriteBacks[destination]++; }

    // The 2x black-player hunt: the scale every colour resolve copied at, and
    // the two ways a scale can make a write-back wrong -- the staging size, and
    // a rectangle larger than the image that was copied. Off unless the flag is
    // on; every counter here is reached only through FetchHunt().
    namespace
    {
        constexpr uint32_t kMostResolveLines = 1200;
        constexpr size_t kMostWriteBackScaleAddresses = 64;
        constexpr size_t kMostWriteBackOobLines = 32;
        uint32_t g_resolveLines = 0;
        constexpr size_t kMostKitScaleLines = 64;
        // Sizes the frame's scale turned away from a write-back: one line each,
        // and the cap is what keeps a hunt from listing every full-frame size.
        constexpr size_t kMostWriteBackShapeLines = 16;
        // Addresses whose scale mismatch has been told: one line each.
        std::unordered_set<uint32_t> g_writeBackScaleTold;
        // Addresses whose write-back at the frame's scale has been told: one line each.
        std::unordered_set<uint32_t> g_kitScaleTold;
        // A size whose write-back the scale gate blocked, told once: (width, height).
        std::map<std::pair<uint32_t, uint32_t>, bool> g_writeBackShapeTold;
        // A destination written at a frame, told once: (writtenFrame, destination).
        std::map<std::pair<uint64_t, uint32_t>, bool> g_writeBackOobTold;
    }

    // One line per colour resolve, so a load's kits and a match's full-frame
    // resolves fit: twelve hundred lines, then a single notice.
    void ResolveLog(const char* format, ...)
    {
        va_list arguments;
        va_start(arguments, format);
        RawKitLine(format, arguments);
        va_end(arguments);
        if (++g_resolveLines == kMostResolveLines)
            KitLog("res capped at %u lines", kMostResolveLines);
    }

    // The copy's pixels into guest memory as the Xenos stores them: 2D tiled, with the R/B
    // swap the destination asks for and 8-in-32 endian.
    void ApplyWriteBack(const PendingWriteBack& p, double waitedMs)
    {
        // The image out of the mapped buffer in one go: a pixel at a time, four byte loads
        // each, is slow from memory the CPU does not cache.
        static thread_local std::vector<uint8_t> local;
        const size_t imageBytes = size_t(p.hostWidth) * p.hostHeight * 4;
        local.resize(imageBytes);
        std::memcpy(local.data(), p.staging.mapped, imageBytes);
        const uint8_t* const pixels = local.data();
        // A guest pixel out of the host copy. One pixel when the image is the
        // guest size; otherwise the box the guest pixel covers (a 2x2 block at
        // a 2x frame), averaged, so a whole 512x512 shirt lands in the 256x256
        // guest surface instead of its top-left quarter.
        const auto pixelAt = [&](uint32_t x, uint32_t y, uint8_t out[4]) {
            if (p.hostWidth == p.imageWidth && p.hostHeight == p.imageHeight)
            {
                const uint8_t* const px = &pixels[(size_t(y) * p.hostWidth + x) * 4];
                for (int c = 0; c < 4; c++) out[c] = px[c];
                return;
            }
            // Smaller than the guest surface cannot happen for a write-back, but
            // nearest keeps it well defined if it ever does.
            if (p.hostWidth < p.imageWidth || p.hostHeight < p.imageHeight)
            {
                const uint32_t sx = std::min(p.hostWidth - 1, x * p.hostWidth / p.imageWidth);
                const uint32_t sy = std::min(p.hostHeight - 1, y * p.hostHeight / p.imageHeight);
                const uint8_t* const px = &pixels[(size_t(sy) * p.hostWidth + sx) * 4];
                for (int c = 0; c < 4; c++) out[c] = px[c];
                return;
            }
            const uint32_t sx0 = x * p.hostWidth / p.imageWidth;
            const uint32_t sy0 = y * p.hostHeight / p.imageHeight;
            const uint32_t sx1 = std::min(std::max((x + 1) * p.hostWidth / p.imageWidth, sx0 + 1), p.hostWidth);
            const uint32_t sy1 = std::min(std::max((y + 1) * p.hostHeight / p.imageHeight, sy0 + 1), p.hostHeight);
            uint32_t sum[4] = {}, n = 0;
            for (uint32_t sy = sy0; sy < sy1; sy++)
                for (uint32_t sx = sx0; sx < sx1; sx++)
                {
                    const uint8_t* const px = &pixels[(size_t(sy) * p.hostWidth + sx) * 4];
                    for (int c = 0; c < 4; c++) sum[c] += px[c];
                    n++;
                }
            for (int c = 0; c < 4; c++) out[c] = uint8_t((sum[c] + n / 2) / n);
        };
        // A region past the image the copy came from is read out of bounds of
        // the staging buffer: told once per (destination, frame), and only in a
        // hunt, since a per-frame effect would otherwise fill the file.
        if (FetchHunt() && (p.destX + p.width > p.imageWidth || p.destY + p.height > p.imageHeight) &&
            g_writeBackOobTold.size() < kMostWriteBackOobLines &&
            g_writeBackOobTold.emplace(std::make_pair(p.writtenFrame, p.destination), true).second)
            KitLog("wboob %08X frame %llu dest %u,%u size %ux%u image %ux%u",
                   p.destination, (unsigned long long)p.frame, p.destX, p.destY, p.width, p.height,
                   p.imageWidth, p.imageHeight);
        uint8_t* const base = guest::Base() + p.va;
        // The kit hunt's two questions, answered from the region this write-back
        // actually copies: was the composition zero, and did the zeros land
        // where the guest will read them. Only a kit image, only in a hunt, and
        // nothing is scanned once a cap is reached.
        const bool kitImage = p.imageWidth == 256 && p.imageHeight == 256;
        const bool kitHunt = kitImage && KitWriteBackHunt();
        const uint32_t x0 = std::min(p.destX, p.imageWidth);
        const uint32_t y0 = std::min(p.destY, p.imageHeight);
        const uint32_t x1 = std::min(p.destX + p.width, p.imageWidth);
        const uint32_t y1 = std::min(p.destY + p.height, p.imageHeight);
        // Before the write, so it is the resolve's output and not what the guest
        // held there before. -1 means the region is empty: nothing was copied.
        if (kitHunt && g_kitWriteBackLines < kMostKitWriteBackLines)
        {
            uint64_t zeroBytes = 0, counted = 0;
            for (uint32_t y = y0; y < y1; y++)
                for (uint32_t x = x0; x < x1; x++)
                {
                    uint8_t px[4];
                    pixelAt(x, y, px);
                    for (int c = 0; c < 3; c++) zeroBytes += px[c] == 0;
                    counted += 3;
                }
            g_kitWriteBackLines++;
            KitLog("kitwb va %08X dest %u,%u size %ux%u image %ux%u pitch %u endian %u swap %u frame %llu zero %.1f%%",
                   p.va, p.destX, p.destY, p.width, p.height, p.imageWidth, p.imageHeight, p.pitch,
                   p.endian, p.swap ? 1u : 0u, (unsigned long long)p.frame,
                   counted ? double(zeroBytes) * 100.0 / double(counted) : -1.0);
            if (g_kitWriteBackLines >= kMostKitWriteBackLines && !g_kitWriteBackCapped)
            {
                g_kitWriteBackCapped = true;
                KitLog("hunt: kitwb capped at %u lines", kMostKitWriteBackLines);
            }
        }
        for (uint32_t y = p.destY; y < p.destY + p.height && y < p.imageHeight; y++)
            for (uint32_t x = p.destX; x < p.destX + p.width && x < p.imageWidth; x++)
            {
                uint8_t c[4];
                pixelAt(x, y, c);
                if (p.swap) std::swap(c[0], c[2]);
                const uint32_t word = uint32_t(c[0]) | uint32_t(c[1]) << 8 |
                                      uint32_t(c[2]) << 16 | uint32_t(c[3]) << 24;
                const uint32_t stored = p.endian == 2 ? __builtin_bswap32(word) : word;
                const int32_t at = gpu::TiledOffset2D(int32_t(x), int32_t(y), p.pitchBlocks, 2);
                std::memcpy(base + at, &stored, 4);
            }
        // What actually landed, read back from guest memory at the same tiled
        // offsets: a pitch, tiling or offset mistake writes the pixels somewhere
        // else, and the read-back then differs from what was sent. One line per
        // address, and no scan at all once an address has been told.
        if (kitHunt && g_kitGuestTold.size() < kMostKitGuestAddresses &&
            g_kitGuestTold.find(p.va) == g_kitGuestTold.end())
        {
            // 8-in-32 puts R last in the stored word, so read the three colour
            // bytes where the write put them.
            const int first = p.endian == 2 ? 1 : 0;
            uint64_t zeroBytes = 0, counted = 0;
            for (uint32_t y = y0; y < y1; y++)
                for (uint32_t x = x0; x < x1; x++)
                {
                    const int32_t at = gpu::TiledOffset2D(int32_t(x), int32_t(y), p.pitchBlocks, 2);
                    const uint8_t* px = base + at;
                    for (int c = 0; c < 3; c++) zeroBytes += px[first + c] == 0;
                    counted += 3;
                }
            g_kitGuestTold.insert(p.va);
            KitLog("kitwb guest %08X zero %.1f%% frame %llu", p.va,
                   counted ? double(zeroBytes) * 100.0 / double(counted) : -1.0,
                   (unsigned long long)p.frame);
        }
        gpu::NoteWriteBack();
        // Fetches read guest memory from now on -- unless the copy has been resolved to again
        // since, when it belongs to that later resolve.
        if (p.copy && p.copy->image == p.image && p.copy->writtenFrame == p.writtenFrame)
            p.copy->writtenBack = true;
        g.windowWriteBacks++;
        if (p.width == 256 && p.height == 256)
        {
            // A kit composition: its average colour (R G B), for tools/kits.sh,
            // and how much of it is empty. A player drawn in black is a
            // composition of zeros; the hunt compares this average with what
            // the GPU copy later reads back.
            //
            // "zero" is the fraction of R, G and B bytes that are zero, over
            // every fourth pixel of every fourth row -- the same definition the
            // hunt's readback (renderer_draw.cpp) uses over every pixel, so the
            // two percentages read alike but not identically. The sampling is
            // what keeps the load's composition cost small.
            uint64_t sum[3] = {}, squares[3] = {};
            uint32_t n = 0, zeroBytes = 0;
            uint32_t lo = 255, hi = 0;
            for (uint32_t y = 0; y < 256 && y < p.imageHeight; y += 4)
                for (uint32_t x = 0; x < 256 && x < p.imageWidth; x += 4)
                {
                    uint8_t px[4];
                    pixelAt(x, y, px);
                    for (int c = 0; c < 3; c++)
                    {
                        const uint32_t v = px[c];
                        sum[c] += v;
                        squares[c] += uint64_t(v) * v;
                        zeroBytes += v == 0;
                        lo = std::min(lo, v);
                        hi = std::max(hi, v);
                    }
                    n++;
                }
            if (n)
            {
                const uint8_t avg[3] = { uint8_t(sum[0] / n), uint8_t(sum[1] / n), uint8_t(sum[2] / n) };
                // Mean of the three channels' variances: what an average hides
                // about a kit that is half black and half white.
                double variance = 0;
                for (int c = 0; c < 3; c++)
                    variance += double(squares[c]) / n - double(avg[c]) * avg[c];
                LOGI("kitcompose %08X avg %02X %02X %02X frame %llu min %u max %u zero %.1f%% var %.0f",
                     p.destination, uint32_t(avg[0]), uint32_t(avg[1]), uint32_t(avg[2]),
                     (unsigned long long)p.frame, lo, hi, double(zeroBytes) * 100.0 / (3.0 * n),
                     variance / 3.0);
                NoteComposeAverage(p.destination, avg);
            }
        }
        LOGI("resolve: wrote %ux%u back to %08X..%08X (pitch %u, endian %u, swap %d), frame %llu, %lld ms after it was queued (%.0f ms waiting for the GPU)",
             p.width, p.height, p.destination, p.destination + p.pitchBlocks * ((p.height + 31u) & ~31u) * 4u,
             p.pitch, p.endian, p.swap ? 1 : 0, (unsigned long long)p.frame,
             (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - p.queued).count(),
             waitedMs);
    }

    // Submission `serial` finished on the GPU, waiting for it if it has not.
    void WaitForSubmission(uint64_t serial)
    {
        if (serial > g.submissionSerial)
        {
            // Still in the frame being recorded.
            const bool recording = g.recording;
            Submit(true);
            if (recording && !g.recording) BeginFrame();
            return;
        }
        for (State::Slot& slot : g.slots)
            if (slot.serial == serial && slot.inFlight) { WaitForSlot(slot, "a write-back's copy"); return; }
        // Its slot has been used again since, so it finished.
    }

    void PublishWriteBacksNow()
    {
        if (g_pendingWriteBacks.empty()) return;
        const auto from = std::chrono::steady_clock::now();
        // In order, so the newest is the last to finish.
        WaitForSubmission(g_pendingWriteBacks.back().serial);
        const double waited = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        for (const PendingWriteBack& p : g_pendingWriteBacks)
        {
            ApplyWriteBack(p, waited);
            GiveBackStaging(p.staging);
        }
        g_pendingWriteBacks.clear();
    }

    // A write-back the cap leaves out is said once per destination, and only in
    // a hunt: the first one tells a hunt why a kit stayed on the GPU, and in a
    // normal run every destination a per-frame effect keeps there would print
    // a line to say nothing anyone asked.
    void NoteWriteBackSkipped(uint32_t destination, const char* why)
    {
        if (!FetchHunt()) return;
        static std::unordered_set<uint32_t> told;
        if (!told.insert(destination).second) return;
        LOGI("resolve: write-back of %08X skipped (%s)", destination, why);
    }

    // A shape the scale gate turned away, once per size and only in a hunt: the
    // crowd's colour atlas was one of these and stayed black until its 256x2048
    // was let through, so a hunt wants every other size that is still left on the
    // GPU at a frame scale above 1.
    void NoteWriteBackShapeSkipped(uint32_t destination, uint32_t width, uint32_t height)
    {
        if (!FetchHunt()) return;
        const std::pair<uint32_t, uint32_t> shape(width, height);
        if (g_writeBackShapeTold.size() >= kMostWriteBackShapeLines &&
            g_writeBackShapeTold.find(shape) == g_writeBackShapeTold.end())
            return;
        if (!g_writeBackShapeTold.emplace(shape, true).second) return;
        KitLog("wbskip-scale %08X frame %llu %ux%u", destination,
               (unsigned long long)g.frames, width, height);
    }

    bool QueueWriteBack(Resolved& into, uint32_t destination, uint32_t va, uint32_t destX, uint32_t destY,
                        uint32_t width, uint32_t height, uint32_t pitchBlocks, uint32_t pitch, bool swap,
                        uint32_t endian)
    {
        // What the copy actually takes against the image the scale asked for:
        // once per destination, because a per-frame destination would repeat.
        if (into.scale != 1.0f && FetchHunt() &&
            g_writeBackScaleTold.size() < kMostWriteBackScaleAddresses &&
            g_writeBackScaleTold.insert(destination).second)
        {
            const uint32_t imageWidth = HostOf(into.width, into.scale);
            const uint32_t imageHeight = HostOf(into.height, into.scale);
            KitLog("wbmismatch %08X frame %llu into %ux%u scale %.2f img %ux%u stagingBytes %llu neededBytes %llu",
                   destination, (unsigned long long)g.frames, into.width, into.height, double(into.scale),
                   imageWidth, imageHeight,
                   (unsigned long long)(uint64_t(into.width) * into.height * 4),
                   (unsigned long long)(uint64_t(imageWidth) * imageHeight * 4));
        }
        if (g_pendingWriteBacks.size() >= kMostPendingWriteBacks) PublishWriteBacksNow();
        PendingWriteBack p;
        // The whole image, not the guest-sized corner of it: at 2x a 256x256 kit
        // destination is resolved into a 512x512 image, so a 256x256 copy would
        // take a quarter of the shirt and leave the rest to the guest as zeros.
        const uint32_t hostWidth = HostOf(into.width, into.scale);
        const uint32_t hostHeight = HostOf(into.height, into.scale);
        // A crowd atlas 256x2048 is a 512x4096 copy at 2x, 8 MB of staging for
        // one write-back: publish what is already queued before taking another,
        // so a load cannot hold dozens of them at once. Smaller copies keep
        // piling up to the cap as before.
        if (uint64_t(hostWidth) * hostHeight * 4 > (4ull << 20)) PublishWriteBacksNow();
        if (!TakeStaging(VkDeviceSize(hostWidth) * hostHeight * 4, p.staging)) return false;
        p.copy = &into;
        p.image = into.image;
        p.writtenFrame = into.writtenFrame;
        p.frame = g.frames;
        p.destination = destination;
        p.va = va;
        p.destX = destX; p.destY = destY; p.width = width; p.height = height;
        p.imageWidth = into.width; p.imageHeight = into.height;
        p.hostWidth = hostWidth; p.hostHeight = hostHeight;
        p.pitchBlocks = pitchBlocks; p.pitch = pitch; p.swap = swap; p.endian = endian;
        p.queued = std::chrono::steady_clock::now();

        RecordBarrier(into.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0, VK_ACCESS_TRANSFER_READ_BIT, kShaderStages,
                      VK_PIPELINE_STAGE_TRANSFER_BIT);
        const VkImage image = into.image;
        const VkBuffer buffer = p.staging.buffer;
        const uint32_t w = hostWidth, h = hostHeight;
        Record([=](VkCommandBuffer command) {
            VkBufferImageCopy region{};
            region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
            // From the image's top-left and over all of it: the write-back maps
            // guest (x, y) onto the host box it covers, so the buffer must hold
            // every host pixel, not only the guest-sized corner.
            region.imageExtent = { w, h, 1 };
            vkCmdCopyImageToBuffer(command, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &region);
            VkBufferMemoryBarrier toHost{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
            toHost.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            toHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            toHost.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toHost.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toHost.buffer = buffer;
            toHost.size = VK_WHOLE_SIZE;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                                 0, nullptr, 1, &toHost, 0, nullptr);
        });
        RecordBarrier(into.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, VK_ACCESS_SHADER_READ_BIT,
                      VK_PIPELINE_STAGE_TRANSFER_BIT, kShaderStages);
        // The submission it goes out in: this one, sent now so the GPU starts on it.
        p.serial = g.submissionSerial + 1;
        g_pendingWriteBacks.push_back(p);
        // files/sync_writeback: each one waited for at once, as before, to compare.
        static const bool sync =
#ifdef PES17_ANDROID
            access((android::GetPaths().external + "/sync_writeback").c_str(), F_OK) == 0;
#else
            false;
#endif
        if (sync) { PublishWriteBacksNow(); return true; }
        Submit(false);
        BeginFrame();
        return true;
    }
}

void vk::renderer::PublishWriteBacks()
{
    if (!g.device) return;
    detail::PublishWriteBacksNow();
}

void vk::renderer::Resolve(const gpu::RegisterFile& r)
{
    Stopwatch watch(g.resolveNanoseconds);
    if (!g.device) return;
    const gpu::CopyControl control{ r[gpu::RB_COPY_CONTROL] };
    VkRect2D rect{};
    ScissorOf(r, rect);
    const uint32_t destination = r[gpu::RB_COPY_DEST_BASE] & ~0xFFFu;
    const gpu::SurfaceInfo surface{ r[gpu::RB_SURFACE_INFO] };
    const gpu::ColorInfo colour{ r[gpu::RB_COLOR_INFO] };
    // The title reads the scene's depth back as an ordinary texture: a soft
    // particle fades where it meets geometry, and one that cannot find the depth
    // does not fade at all. Skipping this resolve is why the sprites are opaque
    // and the frame sits under a white wash.
    if (control.FromDepth())
    {
        const gpu::DepthInfo depthInfo{ r[gpu::RB_DEPTH_INFO] };
        Target* from = FindTarget(DepthKey(depthInfo.BaseTile(), uint32_t(g.depthFormat),
                                           surface.MsaaSamples()));
        if (!from) { Skip("resolve of a depth surface never drawn into"); SubmitIfFilling(); return; }
        if (!g.recording && !BeginFrame()) { Skip("no command buffer"); return; }
        g.resolves++;
        EndPass();

        uint32_t width = std::min(rect.extent.width, from->width - uint32_t(rect.offset.x));
        uint32_t height = std::min(rect.extent.height, from->height - uint32_t(rect.offset.y));

        // The sun shadow map is one 1024x2048 surface holding two cascades, and
        // the title fills it with two resolves: the first to the surface's base,
        // the second to its lower half, four megabytes on, describing itself as
        // a surface of its own. The world's shaders then bind the whole thing,
        // at the first address, as one texture. Keeping an image per resolve
        // address gave that fetch the first cascade alone, stretched over the
        // lookup for both -- every shadow the near cascade casts landed twice as
        // far down the atlas as it should, and the far cascade was never read.
        // So a resolve that lands inside a surface an earlier resolve this frame
        // started is copied into that surface's image, at the row it lands on.
        const gpu::CopyDestPitch destPitch{ r[gpu::RB_COPY_DEST_PITCH] };
        const gpu::CopyDestInfo destInfo{ r[gpu::RB_COPY_DEST_INFO] };
        const uint32_t texelBytes = std::max(1u, gpu::TextureFormatOf(destInfo.Format()).bitsPerBlock / 8);
        const uint32_t rowBytes = destPitch.Pitch() * texelBytes;
        uint32_t surfaceBase = destination, row = 0;
        for (const auto& [base, known] : g.resolveSurfaces)
            if (known.frame == g.frames && base < destination &&
                destination - base < known.bytes && known.rowBytes == rowBytes && rowBytes &&
                (destination - base) % rowBytes == 0)
            {
                surfaceBase = base;
                row = (destination - base) / rowBytes;
                break;
            }
        if (surfaceBase == destination && rowBytes)
            g.resolveSurfaces[destination] = { rowBytes * std::min(destPitch.Height(), 8192u),
                                               rowBytes, g.frames };

        // A resolve lands where its rectangle sits: one that starts 16 rows down
        // the EDRAM surface starts 16 rows down the texture too, as Xenia's
        // copy_dest_coordinate_info has it. The shadow cascades are resolved
        // from the draw scissor rounded down to 8, which moves with the camera;
        // writing them at row 0 moved every shadow the atlas casts by that many
        // texels, and by a different amount as the view turned.
        const uint32_t destX = uint32_t(rect.offset.x);
        const uint32_t destY = row + uint32_t(rect.offset.y);

        Resolved& into = ResolveCopyFor(surfaceBase);
        // Sized for the whole surface, so the lower half has somewhere to go.
        const uint32_t imageWidth = std::max(destX + width, std::min(destPitch.Pitch(), 4096u));
        const uint32_t imageHeight = std::max(destY + height,
                                              std::min(destPitch.Height(), 4096u));
        const bool firstThisFrame = into.writtenFrame != g.frames;
        if (!destination || !width || !height ||
            !MakeResolveImage(into, imageWidth, imageHeight, from->format, true, firstThisFrame, from->scale))
        {
            Skip("depth resolve destination image");
            SubmitIfFilling();
            return;
        }
        width = std::min(width, into.width > destX ? into.width - destX : 0u);
        height = std::min(height, into.height > destY ? into.height - destY : 0u);
        const bool keep = into.writtenFrame == g.frames;
        into.writtenFrame = g.frames;

        constexpr VkImageAspectFlags kBoth =
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        VkImage fromImage = BeginReadingDepth(*from, rect.offset, width, height);
        if (!fromImage) { Skip("depth resolve of a multisampled surface"); SubmitIfFilling(); return; }
        // The second cascade keeps the first: it comes out of the layout the
        // first left it in rather than out of UNDEFINED, which may discard.
        RecordBarrier(into.image, kBoth,
                      keep ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      0, VK_ACCESS_TRANSFER_WRITE_BIT, kShaderStages, VK_PIPELINE_STAGE_TRANSFER_BIT);

        // A copy rather than a blit: depth cannot be filtered on the way through,
        // and a plain copy asks nothing of the format beyond being transferable.
        // In Vulkan 1.1 (VUID-VkImageCopy-srcSubresource-01700), depth/stencil formats
        // must copy VK_IMAGE_ASPECT_DEPTH_BIT and VK_IMAGE_ASPECT_STENCIL_BIT separately.
        VkImageCopy copies[2]{};
        uint32_t copyCount = 1;
        copies[0].srcSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 };
        const float s = from->scale;
        copies[0].srcOffset = Scaled(rect.offset.x, rect.offset.y, 0, s);
        copies[0].dstSubresource = copies[0].srcSubresource;
        copies[0].dstOffset = Scaled(int32_t(destX), int32_t(destY), 0, s);
        // Rounded at a fractional scale, so kept inside both images.
        const auto room = [](uint32_t size, int32_t at) { return size > uint32_t(at) ? size - uint32_t(at) : 0u; };
        copies[0].extent = { std::min({ HostOf(width, s), room(HostOf(from->width, s), copies[0].srcOffset.x),
                                        room(HostOf(into.width, s), copies[0].dstOffset.x) }),
                             std::min({ HostOf(height, s), room(HostOf(from->height, s), copies[0].srcOffset.y),
                                        room(HostOf(into.height, s), copies[0].dstOffset.y) }), 1 };

        if (from->format == VK_FORMAT_D24_UNORM_S8_UINT || from->format == VK_FORMAT_D32_SFLOAT_S8_UINT)
        {
            copies[1] = copies[0];
            copies[1].srcSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
            copies[1].dstSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
            copyCount = 2;
        }

        const VkImage intoImage = into.image;
        Record([=](VkCommandBuffer command) {
            vkCmdCopyImage(command, fromImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           intoImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, copyCount, copies);
        });

        RecordBarrier(into.image, kBoth,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                      VK_PIPELINE_STAGE_TRANSFER_BIT, kShaderStages);
        EndReadingDepth(*from);
        g.depthResolves++;
        ClearAfterResolve(r, control);
        if (!SubmitIfFilling()) Skip("frame submission failed");
        return;
    }

    // The registers name the surface, and the last pass recorded is not always
    // it: the world's is resolved after a later pass has bound its own.
    const TargetKey sourceKey{ colour.BaseTile(), surface.Pitch(),
                               uint32_t(ColourFormatFor(colour.Format())),
                               surface.MsaaSamples(), false };
    Target* source = FindTarget(sourceKey);
    uint32_t gridScaleX = 1, gridScaleY = 1;
    if (!source)
    {
        // The same EDRAM surface described another way: PES 2017 draws a 4x
        // surface at pitch 640 and resolves it as a 1x one at pitch 1280, the
        // samples' row read as pixels. The bytes are the target drawn at that
        // tile in that format, whatever the pitch and sample count say now.
        for (auto& [key, target] : g.targets)
            if (!key.depth && key.baseTile == sourceKey.baseTile && key.format == sourceKey.format)
            {
                static bool told = false;
                if (!told)
                {
                    told = true;
                    LOGI("renderer: resolving tile %u (pitch %u, x%u) from the target drawn there"
                         " at pitch %u, x%u", sourceKey.baseTile, sourceKey.pitch, sourceKey.samples,
                         key.pitch, key.samples);
                }
                source = &target;
                // A 4x surface (2x2 samples a pixel) read as a 1x one at twice the
                // pitch is its sample grid, twice the size each way; a 2x one
                // (two samples stacked) is twice as tall. The target here holds
                // one colour a pixel (MSAA is off on phones), so the copy scales.
                if (sourceKey.samples == 0 && key.samples == 2 && sourceKey.pitch == key.pitch * 2)
                    gridScaleX = gridScaleY = 2;
                else if (sourceKey.samples == 0 && key.samples == 1 && sourceKey.pitch == key.pitch)
                    gridScaleY = 2;
                break;
            }
    }
    if (!source)
    {
        // Which surface, against the ones drawn into: the mismatch is the bug.
        static int told = 0;
        if (told < 4)
        {
            told++;
            std::string known;
            char item[64];
            for (const auto& [key, target] : g.targets)
            {
                std::snprintf(item, sizeof item, " [tile %u pitch %u fmt %u x%u%s]", key.baseTile,
                              key.pitch, key.format, key.samples, key.depth ? " depth" : "");
                known += item;
            }
            LOGW("renderer: resolve of tile %u pitch %u fmt %u (EDRAM fmt %u) x%u to %08X; targets:%s",
                 sourceKey.baseTile, sourceKey.pitch, sourceKey.format, uint32_t(colour.Format()),
                 sourceKey.samples, destination, known.c_str());
        }
        Skip("resolve of a surface never drawn into");
        SubmitIfFilling();
        return;
    }

    // A resolve can arrive with nothing recording -- the one before it may have
    // submitted a full arena share. Its surface is still there.
    if (!g.recording && !BeginFrame()) { Skip("no command buffer"); return; }
    g.resolves++;

    EndPass();

    // The image is the destination surface RB_COPY_DEST_PITCH describes, not
    // the rectangle, and the rectangle lands at its own offset in it -- as
    // the depth resolve above does. The depth of field resolves a 256x152
    // rectangle, rounded up to 8 rows, into a 256x150 surface and fetches
    // 256x150; an image the size of the rectangle put two rows of whatever
    // the target held below the picture, the fetch's v = 1 reached them, and
    // their alpha of 1 -- the blur weight -- spread up through every blur
    // pass into a dark bar along the bottom of the screen when aiming down
    // the sights.
    const gpu::CopyDestPitch destPitch{ r[gpu::RB_COPY_DEST_PITCH] };
    const uint32_t destX = uint32_t(rect.offset.x);
    const uint32_t destY = uint32_t(rect.offset.y);
    const uint32_t surfaceWidth = destPitch.Pitch() ? std::min(destPitch.Pitch(), 4096u)
                                                    : destX + rect.extent.width;
    const uint32_t surfaceHeight = destPitch.Height() ? std::min(destPitch.Height(), 4096u)
                                                      : destY + rect.extent.height;
    const auto room = [](uint32_t size, uint32_t at) { return size > at ? size - at : 0u; };
    const uint32_t width = std::min({ rect.extent.width, room(surfaceWidth, destX),
                                      room(source->width * gridScaleX, destX) });
    const uint32_t height = std::min({ rect.extent.height, room(surfaceHeight, destY),
                                       room(source->height * gridScaleY, destY) });
    Resolved& into = ResolveCopyFor(destination);
    const bool firstThisFrame = into.writtenFrame != g.frames;
    // The copy converts to the destination's format, as the console's resolve
    // does. PES 2017 lights its scene into a 7e3 target (half floats here, up to
    // about 32) and resolves it to 8_8_8_8 for the post chain, which counts on
    // the [0, 1] that conversion leaves: kept as half floats, the bright pass and
    // the tone map read the unclamped scene and the 3D view came out white. The
    // blit does the conversion and the clamp.
    const gpu::CopyDestInfo destInfo{ r[gpu::RB_COPY_DEST_INFO] };
    const bool floatSource = source->format == VK_FORMAT_R16G16B16A16_SFLOAT ||
                             source->format == VK_FORMAT_R16G16_SFLOAT ||
                             source->format == VK_FORMAT_R32_SFLOAT ||
                             source->format == VK_FORMAT_R32G32_SFLOAT;
    VkFormat copyFormat = source->format;
    if (floatSource && destInfo.NumberFormat() == 0)
    {
        if (destInfo.Format() == 6) copyFormat = VK_FORMAT_R8G8B8A8_UNORM;                 // 8_8_8_8
        else if (destInfo.Format() == 7) copyFormat = VK_FORMAT_A2B10G10R10_UNORM_PACK32;  // 2_10_10_10
    }
    if (!destination || !width || !height ||
        !MakeResolveImage(into, surfaceWidth, surfaceHeight, copyFormat, false,
                          firstThisFrame, source->scale))
    {
        Skip("resolve destination image");
        SubmitIfFilling();
        return;
    }
    into.writtenFrame = g.frames;
    into.from = sourceKey;
    into.guestFormat = destInfo.Format();
    into.writtenBack = false;
    // Every colour resolve, with the scale it copied at and the image that
    // scale made. The row is the one resolveSurfaces' own search would find,
    // so a destination landing inside another resolve's surface shows as
    // merged; the colour path itself keys on the destination.
    if (FetchHunt() && g_resolveLines < kMostResolveLines)
    {
        uint32_t surfaceBase = destination, row = 0;
        const uint32_t texelBytes = std::max(1u, gpu::TextureFormatOf(destInfo.Format()).bitsPerBlock / 8);
        const uint32_t rowBytes = destPitch.Pitch() * texelBytes;
        for (const auto& [base, known] : g.resolveSurfaces)
            if (known.frame == g.frames && base < destination && destination - base < known.bytes &&
                known.rowBytes == rowBytes && rowBytes && (destination - base) % rowBytes == 0)
            {
                surfaceBase = base;
                row = (destination - base) / rowBytes;
                break;
            }
        ResolveLog("res %08X frame %llu surf %08X %s row %u rect %ux%u at %u,%u srcDims %ux%u scale %.2f img %ux%u",
                   destination, (unsigned long long)g.frames, surfaceBase,
                   surfaceBase == destination ? "same" : "merged", row, width, height, destX, destY,
                   source->width, source->height, double(source->scale),
                   HostOf(surfaceWidth, source->scale), HostOf(surfaceHeight, source->scale));
    }
    // What the destination's memory holds now, to tell later whether the title wrote there.
    into.memoryBytes = std::min(surfaceWidth * surfaceHeight * 4u, 8u << 20);
    into.memorySignature = SampleGuestMemory(destination, into.memoryBytes);
    {
        // Every destination's first resolve, for working out what the title
        // composes on the GPU and reads back as a texture (kits, previews).
        static std::unordered_set<uint32_t> seen;
        if (seen.size() < 4000 && seen.insert(destination).second)
            LOGI("resolve: first to %08X: %ux%u at %u,%u of a %ux%u surface (dest pitch reg %08X info %08X)"
                 " from tile %u pitch %u fmt %u x%u, frame %llu",
                 destination, width, height, destX, destY, surfaceWidth, surfaceHeight,
                 r[gpu::RB_COPY_DEST_PITCH], r[gpu::RB_COPY_DEST_INFO], sourceKey.baseTile, sourceKey.pitch,
                 uint32_t(colour.Format()), sourceKey.samples, (unsigned long long)g.frames);
    }
    if (g_dumpDraws)
    {
        LOGW("DUMP resolve after draw %u: tile %u pitch %u EDRAM fmt %u x%u -> %08X %ux%u at %u,%u (surface %ux%u);"
             " dest fmt %u number %u exp bias %d swap %d; colour exp bias %d",
             g_dumpIndex, sourceKey.baseTile, sourceKey.pitch, uint32_t(colour.Format()), sourceKey.samples,
             destination, width, height, destX, destY, surfaceWidth, surfaceHeight, destInfo.Format(),
             destInfo.NumberFormat(), destInfo.ExpBias(), destInfo.Swap() ? 1 : 0, colour.ExpBias());
    }
    VkImage sourceImage = BeginReadingColour(*source,
                                             { int32_t(destX / gridScaleX), int32_t(destY / gridScaleY) },
                                             (width + gridScaleX - 1) / gridScaleX,
                                             (height + gridScaleY - 1) / gridScaleY);
    if (!sourceImage) { Skip("resolve of a multisampled surface"); SubmitIfFilling(); return; }
    // After the draws that sampled this copy's last contents.
    RecordBarrier(into.image, VK_IMAGE_ASPECT_COLOR_BIT,
                  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  0, VK_ACCESS_TRANSFER_WRITE_BIT, kShaderStages, VK_PIPELINE_STAGE_TRANSFER_BIT);

    VkImageBlit copy{};
    copy.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    const float s = source->scale;
    copy.srcOffsets[0] = Scaled(int32_t(destX / gridScaleX), int32_t(destY / gridScaleY), 0, s);
    copy.srcOffsets[1] = Scaled(int32_t((destX + width) / gridScaleX),
                                int32_t((destY + height) / gridScaleY), 1, s);
    copy.dstSubresource = copy.srcSubresource;
    copy.dstOffsets[0] = Scaled(int32_t(destX), int32_t(destY), 0, s);
    copy.dstOffsets[1] = Scaled(int32_t(destX + width), int32_t(destY + height), 1, s);
    // Rounded at a fractional scale: kept inside both images.
    copy.srcOffsets[1].x = std::min(copy.srcOffsets[1].x, int32_t(HostOf(source->width, s)));
    copy.srcOffsets[1].y = std::min(copy.srcOffsets[1].y, int32_t(HostOf(source->height, s)));
    copy.dstOffsets[1].x = std::min(copy.dstOffsets[1].x, int32_t(HostOf(into.width, s)));
    copy.dstOffsets[1].y = std::min(copy.dstOffsets[1].y, int32_t(HostOf(into.height, s)));
    const VkImage intoImage = into.image;
    const bool exactCopy = gridScaleX == 1 && gridScaleY == 1 &&
                           source->format == copyFormat &&
                           copy.srcOffsets[0].x == copy.dstOffsets[0].x &&
                           copy.srcOffsets[0].y == copy.dstOffsets[0].y &&
                           copy.srcOffsets[1].x == copy.dstOffsets[1].x &&
                           copy.srcOffsets[1].y == copy.dstOffsets[1].y &&
                           copy.srcOffsets[1].x > copy.srcOffsets[0].x &&
                           copy.srcOffsets[1].y > copy.srcOffsets[0].y;
    if (exactCopy)
    {
        VkImageCopy region{};
        region.srcSubresource = copy.srcSubresource;
        region.srcOffset = copy.srcOffsets[0];
        region.dstSubresource = copy.dstSubresource;
        region.dstOffset = copy.dstOffsets[0];
        region.extent = {
            uint32_t(copy.srcOffsets[1].x - copy.srcOffsets[0].x),
            uint32_t(copy.srcOffsets[1].y - copy.srcOffsets[0].y), 1
        };
        Record([=](VkCommandBuffer command) {
            vkCmdCopyImage(command, sourceImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           intoImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        });
    }
    else
    {
        Record([=](VkCommandBuffer command) {
            vkCmdBlitImage(command, sourceImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           intoImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy,
                           VK_FILTER_LINEAR);
        });
    }

    // The corner a smaller fetch of this surface reads (ResolveRing::exact),
    // copied while the image is still a transfer destination's.
    ResolveRing& ring = g.resolvedTo[destination];
    const uint32_t exactWidth = std::min(ring.fetchWidth, into.width);
    const uint32_t exactHeight = std::min(ring.fetchHeight, into.height);
    Resolved* exact = nullptr;
    if (exactWidth && exactHeight && (exactWidth < into.width || exactHeight < into.height))
    {
        exact = &ring.exact[ring.newest];
        if (!MakeResolveImage(*exact, exactWidth, exactHeight, copyFormat, false, true, into.scale)) exact = nullptr;
    }
    if (exact)
    {
        RecordBarrier(into.image, VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                      VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                      VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        RecordBarrier(exact->image, VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      0, VK_ACCESS_TRANSFER_WRITE_BIT, kShaderStages, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkImageCopy corner{};
        corner.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        corner.dstSubresource = corner.srcSubresource;
        corner.extent = { HostOf(exactWidth, into.scale), HostOf(exactHeight, into.scale), 1 };
        const VkImage intoImage = into.image, exactImage = exact->image;
        Record([=](VkCommandBuffer command) {
            vkCmdCopyImage(command, intoImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           exactImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &corner);
        });
        RecordBarrier(exact->image, VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                      VK_PIPELINE_STAGE_TRANSFER_BIT, kShaderStages);
        exact->writtenFrame = g.frames;
    }
    RecordBarrier(into.image, VK_IMAGE_ASPECT_COLOR_BIT,
                  exact ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                  exact ? VK_ACCESS_TRANSFER_READ_BIT : VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT, kShaderStages);
    EndReadingColour(*source);

    // In a frame dump, the resolve as it was at this point of the frame, for the crowd's two G-buffers:
    // the same address is resolved to again later, and the end-of-frame images only keep the last.
    if (g_dumpDraws && !exact && (destination == 0x07EB0000u || destination == 0x08370000u || destination == 0x075D0000u) && into.format == VK_FORMAT_R8G8B8A8_UNORM)
    {
        Submit(true);
        const std::vector<uint8_t> pixels = ReadColourImage(
            into.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, into.width, into.height, 4);
#ifdef PES17_ANDROID
        if (!pixels.empty())
        {
            const std::string dir = android::GetPaths().external + "/frame_images";
            mkdir(dir.c_str(), 0775);
            char name[96];
            std::snprintf(name, sizeof name, "/at_%08X_%u", destination, g_dumpIndex);
            if (std::FILE* out = std::fopen((dir + name + ".pnm").c_str(), "wb"))
            {
                std::fprintf(out, "P6\n%u %u\n255\n", into.width, into.height);
                for (size_t i = 0; i + 3 < pixels.size(); i += 4) std::fwrite(&pixels[i], 1, 3, out);
                std::fclose(out);
            }
            if (std::FILE* out = std::fopen((dir + name + "_a.pgm").c_str(), "wb"))
            {
                std::fprintf(out, "P5\n%u %u\n255\n", into.width, into.height);
                for (size_t i = 0; i + 3 < pixels.size(); i += 4) std::fwrite(&pixels[i + 3], 1, 1, out);
                std::fclose(out);
            }
        }
#endif
    }

    // (Up to 1024x1024: an unlicensed team's kit pattern is drawn on the GPU at that size and resolved,
    // and the title's CPU converts it to the 5_6_5 texture the kit is composed from. Held to 512 it read
    // zeros and every unlicensed kit came out black.)
    // Write-back. The console's resolve writes guest memory, and PES 2017 builds
    // its kits that way: each player's shirt, numbers and name are drawn and
    // resolved once during the load, and the textures the match then fetches are
    // made from those bytes. Here a resolve stays on the GPU, so the kits came out
    // of zeroed memory -- black players. Small 8_8_8_8 resolves are written back
    // the first couple of times their destination is used: synchronously, since
    // the title reads them as soon as its fence passes, which the command
    // processor signals without waiting for this GPU.
    // The crowd's colour atlas is the other case: the title draws 256x2048 swatches, resolves them, and
    // packs the memory into the DXT1 atlas on the CPU, so a resolve that tall has to land in memory too
    // (held to 1024 it read zeros and the whole crowd was black). Area, not each side, is what costs.
    //
    // A kit's 256x256 composition, and the crowd's 256x2048, 512x512 and 32x32
    // swatches, are the resolves that are written back at 2x. Each is composed
    // once when the title loads and read from guest memory after that, so the
    // write-back has to land even though the frame's scale is not the guest's.
    // Their own scale is still 1 (the scene scale only applies to full-frame
    // surfaces), but at a 2x frame a 256x256 image is 512x512: the write-back
    // copies that whole image and averages it down to the guest surface, where
    // a copy of the guest-sized corner used to take only a quarter of it.
    // Without it every kit reads zeros -- every player black -- and the crowd's
    // atlas packs from zeros -- a black stand. Every other shape, a full-frame
    // 1280x720 resolve among them, stays on the GPU at 2x, as before.
    const bool composed = (into.width == 256 && (into.height == 256 || into.height == 2048)) ||
                          (into.width == 512 && into.height == 512) ||
                          (into.width == 32 && into.height == 32);
    // Everything the gate asks except the frame's scale: the shape a write-back
    // is for at all.
    const bool composableShape = destInfo.Format() == 6 && into.format == VK_FORMAT_R8G8B8A8_UNORM &&
                                 surfaceWidth <= 2048 && surfaceHeight <= 2048 &&
                                 uint64_t(surfaceWidth) * surfaceHeight <= 1024u * 1024u &&
                                 into.scale == 1.0f;
    if (composableShape && (g.scale == 1 || composed))
    {
        // One line per destination that reached this gate, only in a hunt: the
        // gate is what the 2x fix changed, and the image size says the copy the
        // write-back reads was the 256x256 one, not a scaled one.
        if (FetchHunt() && g_kitScaleTold.size() < kMostKitScaleLines &&
            g_kitScaleTold.insert(destination).second)
            KitLog("kitwb-scale %08X frame %llu scale %d guest %ux%u img %ux%u", destination,
                   (unsigned long long)g.frames, int(g.scale), into.width, into.height,
                   HostOf(into.width, into.scale), HostOf(into.height, into.scale));
        // The first 64 resolves of a destination. The kits reuse their scratch
        // destinations player after player -- a few dozen times in a load, in
        // bursts that any rule about how recently a destination was used took
        // for a screen effect, leaving one player or another in black. Screen
        // effects are resolved every frame, thousands of times a match, and stop
        // costing a stall once their 64 are spent.
        // And once a destination has been resolved in back-to-back frames eight
        // times it is a per-frame effect, and is left alone sooner: each
        // write-back stalls the CPU until the GPU is idle, and 697 of them at the
        // start of a match took the frame rate with them.
        struct Use { uint32_t times = 0, consecutive = 0; uint64_t frame = UINT64_MAX; };
        // Back-to-back frames before a destination counts as a per-frame effect. The match
        // intro opens with a dozen new ones at once (a 640x360 and 320x180 chain, the crowd's
        // 64x1664 to 16x416 atlases); at eight frames each that was 100-odd stalls, 740 ms of
        // them in its first eight frames, and the intro fell to 7 fps.
        constexpr uint32_t kPerFrameAfter = 3;
        // The destination image is the kit's: a 256x256 resolve is a shirt composed
        // during the load and fetched long after, so one dropped write-back leaves
        // the guest memory a fetch reads at zero.
        const bool kitCopy = into.width == 256 && into.height == 256;
        // On by default: a kit's composition is read from guest memory long
        // after it is drawn, so one dropped write-back leaves that player black
        // for the rest of the match. files/kit_cap restores the old per-frame
        // rule for a comparison; the address cap below bounds the cost instead.
        static const bool kitNoCap = !env::Flag("PES17_KIT_CAP");
        static std::unordered_map<uint32_t, Use> uses;
        Use& use = uses[destination];
        if (use.frame + 1 == g.frames) use.consecutive++;
        use.frame = g.frames;
        uint32_t& times = use.times;
        const bool everyFrame = !g_noWriteBackCap && (times >= 12 || use.consecutive >= kPerFrameAfter)
                                && !(kitNoCap && kitCopy);

        times++;
        const uint32_t va = kernel::FromPhysical(destination);
        const bool kitAddressCapped = kitNoCap && kitCopy && !everyFrame && va &&
                                      KitAddressCapped(destination);
        const char* action = nullptr;
        if (!everyFrame && va && !kitAddressCapped)
        {
            const gpu::CopyDestPitch pitchInfo{ r[gpu::RB_COPY_DEST_PITCH] };
            if (QueueWriteBack(into, destination, va, destX, destY, width, height,
                               (std::max(pitchInfo.Pitch(), 1u) + 31u) & ~31u, pitchInfo.Pitch(),
                               destInfo.Swap(), destInfo.Endian()))
            {
                if (kitNoCap && kitCopy) NoteKitAddressWritten(destination);
                action = "queued";
            }
            else
            {
                NoteWriteBackSkipped(destination, "no staging buffer");
                action = "skip-staging";
            }
        }
        else if (!va)
        {
            NoteWriteBackSkipped(destination, "no guest mapping");
            action = "skip-mapping";
        }
        else if (!kitAddressCapped)
        {
            NoteWriteBackSkipped(destination, times >= 12 ? "times cap" : "consecutive-frame cap");
            action = times >= 12 ? "skip-times" : "skip-consecutive";
        }
        else
        {
            // Its two hundred are spent and kitskip has told; say it as a times cap.
            action = "skip-times";
        }
        if (action && kitCopy && FetchHunt())
            KitCopyLog("kitcopy %08X frame %llu size %ux%u dest %u,%u action %s",
                       destination, (unsigned long long)g.frames, width, height, destX, destY, action);
    }
    else if (composableShape)
    {
        // Only a frame scale above 1 and a shape not composed at load reaches
        // here: the line is what another exception would be found from.
        NoteWriteBackShapeSkipped(destination, into.width, into.height);
    }
    ClearAfterResolve(r, control);
    if (!SubmitIfFilling()) Skip("frame submission failed");
}

namespace vk::renderer::detail
{
    // PES17_PURGE_MATCH (files/purge_match): the experiment for a player who
    // comes out black. The cache keeps the previous match's kit textures, and a
    // fetch that finds a stale entry binds it instead of the kit just composed.
    // Emptying the cache before every match, rematches included, tests that: if
    // the black player goes, the cache held the wrong texture.
    //
    // No new release path: the cache already evicts down to its budget, so the
    // purge lowers the budget to its floor for a few seconds, letting the next
    // passes release every texture idle past its grace, then puts it back. The
    // procedure hook (pes_hooks.cpp, 82F9CCE8) only raises the request; this
    // takes it once per swap, so a request is never lost between frames.
    void PollMatchPurge()
    {
        static const bool on = env::Flag("PES17_PURGE_MATCH");
        if (!on) return;
        constexpr uint32_t kPurgeFrames = 180;   // three seconds at sixty
        constexpr uint64_t kFloor = 48ull << 20; // SetBudget's own floor
        static uint32_t pending = 0;
        static uint64_t saved = 0;
        if (pending == 0)
        {
            if (!match::PurgeTextures().exchange(false, std::memory_order_acq_rel)) return;
            saved = vk::textures::Budget();
            pending = kPurgeFrames;
            vk::textures::SetBudget(kFloor);
            LOGI("purge: budget %llu MB -> 48 MB for %u frames, %llu MB held",
                 (unsigned long long)(saved >> 20), pending,
                 (unsigned long long)(vk::textures::LiveBytes() >> 20));
        }
        else if (--pending == 0)
        {
            // A budget the phone asked for (onTrimMemory) is its answer, not
            // ours to overwrite.
            if (vk::textures::Budget() == kFloor)
            {
                vk::textures::SetBudget(saved);
                LOGI("purge: budget restored to %llu MB, %llu MB held",
                     (unsigned long long)(saved >> 20),
                     (unsigned long long)(vk::textures::LiveBytes() >> 20));
            }
            else
                LOGI("purge: budget left at %llu MB (someone else changed it)",
                     (unsigned long long)(vk::textures::Budget() >> 20));
        }
    }
}

// The frame is whatever the title swaps to: the front buffer the swap packet
// names, which a resolve filled like any other destination. A resolve the size
// of the display is not the frame for being that size -- the title keeps the
// screen in one for the next frame's blur, before the interface is drawn.
static int g_captureBurst = 0;   // consecutive frames still to dump after a CAPTURE

static std::atomic<bool> g_cacheFlushRequested{ false };
void vk::renderer::RequestCacheFlush() { g_cacheFlushRequested.store(true, std::memory_order_release); }

void vk::renderer::Swap(uint32_t frontBuffer)
{
    if (!g.device) return;
    // A frame's write-backs are in guest memory before the next frame starts.
    detail::PublishWriteBacksNow();
    if (g_cacheFlushRequested.exchange(false, std::memory_order_acq_rel)) vk::renderer::detail::FlushShaderCache();
    // files/fetch_probe: the hunt's full fetch log for a window of frames, which
    // a player starts by touching a file while the match runs.
    detail::PollFetchProbe();
    // files/purge_match: the black-player experiment, taken once a swap.
    detail::PollMatchPurge();
    {
        using namespace vk::renderer::detail;
#ifdef PES17_ANDROID
        // The capture button (GameActivity writes files/capture_request): keep the
        // last frames' draw counts and times, and on a request print them with the
        // frame number, then dump the next frame, so a flicker the user just saw can
        // be matched to what the renderer did around it.
        {
            struct FrameNote { uint32_t swap, draws; uint32_t ms; };
            static FrameNote ring[240];
            static uint32_t count = 0;
            static auto last = std::chrono::steady_clock::now();
            const auto now = std::chrono::steady_clock::now();
            ring[count % 240] = { count, g_frameDraw,
                uint32_t(std::chrono::duration_cast<std::chrono::milliseconds>(now - last).count()) };
            last = now; count++;
            // Once a second: what tools/live.py watches (frame rate, worst frame, draw counts,
            // and how many frames in a row had the same draw count -- a frozen scene).
            {
                static uint32_t swaps = 0, worst = 0, dMin = ~0u, dMax = 0, same = 0, lastDraws = ~0u;
                static auto windowStart = now;
                const uint32_t ms = ring[(count - 1) % 240].ms;
                swaps++; worst = std::max(worst, ms);
                dMin = std::min(dMin, g_frameDraw); dMax = std::max(dMax, g_frameDraw);
                same = (g_frameDraw == lastDraws) ? same + 1 : 0; lastDraws = g_frameDraw;
                if (now - windowStart >= std::chrono::seconds(1))
                {
                    LOGW("tele: fps %u worst %u draws %u-%u same %u swap %u", swaps, worst, dMin, dMax, same, count);
                    swaps = 0; worst = 0; dMin = ~0u; dMax = 0; windowStart = now;
                }
            }
            static uint32_t polled = 0;
            if (++polled % 6 == 0)
            {
                const std::string request = android::GetPaths().external + "/capture_request";
                if (access(request.c_str(), F_OK) == 0)
                {
                    unlink(request.c_str());
                    LOGW("capture: requested at swap %u; the last %u frames (swap draws ms):", count, std::min(count, 240u));
                    std::string line;
                    for (uint32_t i = count > 240 ? count - 240 : 0; i < count; i++)
                    {
                        const FrameNote& n = ring[i % 240];
                        char t[40]; std::snprintf(t, sizeof t, " %u:%u:%u", n.swap, n.draws, n.ms);
                        line += t;
                        if (line.size() > 700) { LOGW("capture:%s", line.c_str()); line.clear(); }
                    }
                    if (!line.empty()) LOGW("capture:%s", line.c_str());
                    kernel::DumpYieldStacks(int(count % 1000) + 1);   // a fresh budget per capture
                    crash::DumpAllThreads("CAPTURE button");   // where every guest thread is (for a hang)
                    g_captureBurst = 8;
                    if (FILE* f = std::fopen((android::GetPaths().external + "/dump_frame").c_str(), "w")) std::fclose(f);
                }
                // The skip report's ring and first-per table, on the same button:
                // `adb shell touch .../files/skip_dump` prints them and the file goes.
                const std::string skipDump = android::GetPaths().external + "/skip_dump";
                if (access(skipDump.c_str(), F_OK) == 0)
                {
                    unlink(skipDump.c_str());
                    DumpSkipDiagnostics("skip_dump", /*ring=*/true);
                }
            }
        }
#endif
        g_frameDraw = 0;
        // The CSV's compile counters: what this run has linked and built so far,
        // which the telemetry writer differences once a second. Read on the thread
        // that owns them, a store each swap.
        telemetry::Compiles(g.pipelinesLinked, g.shadersBuiltAtDraw);
        static uint32_t tick = 0;
        if (++tick % 20 == 0)
        {
            unsigned lo = 0, hi = 0xFFFFFFFFu;
#ifdef PES17_ANDROID
            if (FILE* f = std::fopen((android::GetPaths().external + "/draw_range").c_str(), "r"))
            {
                if (std::fscanf(f, "%u %u", &lo, &hi) < 1) { lo = 0; hi = 0xFFFFFFFFu; }
                std::fclose(f);
            }
#endif
            g_drawLo = lo; g_drawHi = hi;
            g_noWriteBackCap = access((android::GetPaths().external + "/no_writeback_cap").c_str(), F_OK) == 0;
            g_noVertexReuse = access((android::GetPaths().external + "/no_vertex_reuse").c_str(), F_OK) == 0;
        }
    }
#ifdef PES17_ANDROID
    {
        static uint32_t swaps = 0;
        if (++swaps % 120 == 0)
        {
            std::vector<uint64_t> skip;
            if (FILE* f = std::fopen((android::GetPaths().external + "/skip_ps").c_str(), "r"))
            {
                unsigned long long hash = 0;
                while (std::fscanf(f, "%llx", &hash) == 1) skip.push_back(hash);
                std::fclose(f);
            }
            if (skip != vk::renderer::detail::g_skipPixelShaders) LOGW("skip_ps: %zu shaders", skip.size());
            vk::renderer::detail::g_skipPixelShaders = std::move(skip);
        }
    }
#endif
    // Frame dump: a file named dump_frame in the app's folder turns the draw log
    // on for exactly one frame (this swap to the next).
    {
        static bool armed = false, samplesDue = false;
        // The dumped frame was submitted at the end of the last swap: its images
        // are read now, before this frame's work goes to the queue.
        if (samplesDue) { samplesDue = false; vk::renderer::detail::LogTargetSamples(); LOGW("DUMP samples end"); }
        if (armed)
        {
            const bool lite = vk::renderer::detail::g_dumpHeaders;
            vk::renderer::detail::g_dumpDraws = false; vk::renderer::detail::g_dumpHeaders = false; armed = false;
            if (!lite)
            {
                vk::renderer::detail::SnapshotForSamples();
                samplesDue = true;
            }
            LOGW("DUMP frame ends");
#ifdef PES17_ANDROID
            if (g_captureBurst > 0 && --g_captureBurst > 0)
                if (FILE* f = std::fopen((android::GetPaths().external + "/dump_frame").c_str(), "w")) std::fclose(f);
#endif
        }
        else if (vk::renderer::detail::DumpRequested())
        {
            // A CAPTURE burst logs only the draws: the full dump costs about two seconds a frame.
            if (g_captureBurst > 0) vk::renderer::detail::g_dumpHeaders = true;
            else vk::renderer::detail::g_dumpDraws = true;
            vk::renderer::detail::g_dumpIndex = 0; armed = true;
            LOGW("DUMP frame begins (swap to %08X)", frontBuffer);
        }
    }
    // Live statistics, always on: what the renderer has done since the last
    // line (on the GPU thread, so the counters need no lock). Draws against
    // draws recorded, and why the rest were skipped, say whether a black or
    // blank screen is nothing being drawn or something being drawn wrongly.
    {
        static uint64_t swaps = 0, lastDraws = 0, lastRecorded = 0, lastResolves = 0;
        static std::map<const char*, uint64_t> lastSkipped;
        if (++swaps % 600 == 0)
        {
            std::string skipped;
            char item[160];
            for (const auto& [why, count] : g.skipped)
                if (count > lastSkipped[why])
                {
                    std::snprintf(item, sizeof item, " [%s x%llu]", why, (unsigned long long)(count - lastSkipped[why]));
                    skipped += item;
                    lastSkipped[why] = count;
                }
            static auto lastAt = std::chrono::steady_clock::now();
            const auto nowAt = std::chrono::steady_clock::now();
            const double took = std::chrono::duration<double>(nowAt - lastAt).count();
            lastAt = nowAt;
            static uint64_t lastFence = 0;
            const uint64_t fence = g.fenceNanoseconds;
            LOGI("perf: %.1f fps over the last 600 swaps (%.1f ms a frame); vertex data %.1f MB copied, %.1f MB reused a frame;"
                 " %.2f ms a frame waiting for the GPU; %llu write-backs",
                 600.0 / took, took * 1000.0 / 600.0, g.vertexBytesCopied / 600.0 / 1048576.0,
                 g.vertexBytesReused / 600.0 / 1048576.0, (fence - lastFence) / 600.0 / 1e6,
                 (unsigned long long)g.windowWriteBacks);
            {
                // The process's CPU time (user + system, every thread) over the window, a frame, and
                // whether the crowd was drawn in it (the flip is made after this report's frame).
                static double lastCpu = 0.0;
                rusage usage{};
                getrusage(RUSAGE_SELF, &usage);
                const double cpu = double(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) +
                                   double(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1e6;
                LOGI("perf: cpu %.2f ms a frame (%.0f%% of a core), crowd %s", (cpu - lastCpu) * 1000.0 / 600.0,
                     (cpu - lastCpu) / took * 100.0, CrowdOff() ? "off" : "on");
                lastCpu = cpu;
            }
            {
                FenceWaits& waits = gpu::detail::g_fenceWaits;
                const uint64_t calls = waits.calls.exchange(0), ns = waits.nanoseconds.exchange(0);
                const uint64_t sleeps = waits.sleeps.exchange(0), slept = waits.sleptNs.exchange(0);
                const uint64_t yields = waits.yields.exchange(0);
                LOGI("perf: title fence waits %.1f a frame, %.2f ms a frame; inside them %.1f sleeps"
                     " (%.3f ms asked each) and %.1f yields a frame",
                     calls / 600.0, ns / 600.0 / 1e6, sleeps / 600.0, sleeps ? slept / double(sleeps) / 1e6 : 0.0,
                     yields / 600.0);
            }
            lastFence = fence;
            g.vertexBytesCopied = g.vertexBytesReused = 0;
            g.windowWriteBacks = 0;
            uint32_t syncSessionMs = 0, syncSessionAttempts = 0;
            warmup::SyncCompileSpend(syncSessionMs, syncSessionAttempts);
            const std::string skipClasses = SkipClassSummary();
            LOGI("renderer: last 600 swaps: %llu draws (%llu recorded), %llu resolves;"
                 " sync: %u built of %u in %u ms (%u ms the longest)%s;"
                 " sync session: %u ms over %u attempts; skipped:%s; skip classes:%s",
                 (unsigned long long)(g.draws - lastDraws), (unsigned long long)(g.drawsRecorded - lastRecorded),
                 (unsigned long long)(g.resolves - lastResolves),
                 g.syncOk, g.syncAttempts, g.syncTotalMs, g.syncMaxMs,
                 g.syncBroken ? ", breaker tripped" : "",
                 syncSessionMs, syncSessionAttempts,
                 skipped.empty() ? " nothing" : skipped.c_str(),
                 skipClasses.empty() ? " none" : skipClasses.c_str());
            lastDraws = g.draws; lastRecorded = g.drawsRecorded; lastResolves = g.resolves;
            g.syncAttempts = 0;
            g.syncOk = 0;
            g.syncTotalMs = 0;
            g.syncMaxMs = 0;
            MaybeDumpSkipDiagnostics();
            g.skipClasses.clear();
        }
    }
    auto found = g.resolvedTo.find(frontBuffer & ~0xFFFu);
    if (found == g.resolvedTo.end())
    {
        // Nothing is presented for this swap. Say so the first few times, with
        // what was resolved, since that is the whole question.
        static uint64_t misses = 0;
        if (misses++ % 300 < 2)
        {
            std::string known;
            char item[16];
            for (const auto& [address, ring] : g.resolvedTo)
            {
                std::snprintf(item, sizeof item, " %08X", address);
                known += item;
            }
            LOGW("renderer: swap to %08X, which no resolve wrote; resolve destinations:%s",
                 frontBuffer, known.empty() ? " none" : known.c_str());
        }
        return;
    }
    Resolved& frame = found->second.copies[found->second.newest];
    static bool presentedOnce = false;
    if (!presentedOnce) { presentedOnce = true; LOGI("renderer: first frame presented, from the resolve at %08X", frontBuffer); }
    if (!frame.image || frame.depth) return;
    if (!g.recording && !BeginFrame()) return;
    EndPass();
    if (Target* source = FindTarget(frame.from)) source->presented++;

    // Copying the frame into an image of its own, rather than handing the
    // resolve's to the window thread, keeps the next frame from overwriting it.
    const uint32_t index = g.presentIndex;
    VkImage present = g.present[index];
    NoteSwapSource(found->second.newest,
                   frame.writtenFrame == UINT64_MAX ? -1 : int64_t(g.frames) - int64_t(frame.writtenFrame), index);
    vk::WaitUntilTaken(g.presentSerial[index]);

    RecordBarrier(frame.image, VK_IMAGE_ASPECT_COLOR_BIT,
                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                  kShaderStages, VK_PIPELINE_STAGE_TRANSFER_BIT);
    const bool probing = BlackProbeEnabled();
    if (probing)
    {
        const VkOffset3D size = Scaled(int32_t(frame.width), int32_t(frame.height), 1, frame.scale);
        ProbeCopy(frame.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, uint32_t(size.x), uint32_t(size.y), 0);
    }
    // After the window's copy out of it, and the dumps' and the display
    // table's work on it, the last time round.
    RecordBarrier(present, VK_IMAGE_ASPECT_COLOR_BIT,
                  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  0, VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT);

    VkImageBlit blit{};
    blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    blit.srcOffsets[1] = Scaled(int32_t(frame.width), int32_t(frame.height), 1, frame.scale);
    blit.dstSubresource = blit.srcSubresource;
    blit.dstOffsets[1] = { int32_t(g.presentWidth), int32_t(g.presentHeight), 1 };
    const VkImage frameImage = frame.image;
    Record([=](VkCommandBuffer command) {
        vkCmdBlitImage(command, frameImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       present, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
    });
    if (probing) ProbeCopy(present, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, g.presentWidth, g.presentHeight, 1);
    RecordBarrier(frame.image, VK_IMAGE_ASPECT_COLOR_BIT,
                  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                  VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT, kShaderStages);

    // What a television is handed has been through the display's colour table,
    // so what the window and the frame dumps show has to be too.
    vk::display::Apply(present, g.presentWidth, g.presentHeight,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    RecordBarrier(present, VK_IMAGE_ASPECT_COLOR_BIT,
                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    FinishFrame(present);
}

#endif  // PES17_HAVE_VULKAN
