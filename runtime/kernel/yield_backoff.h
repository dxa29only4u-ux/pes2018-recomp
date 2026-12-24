#pragma once
// A guest that waits by polling -- NtYieldExecution in a loop, or a zero
// KeDelayExecutionThread -- turns sched_yield into a busy loop. On the phone that
// was measured (simpleperf, in a match): the main thread and three worker threads
// spent a quarter of all CPU cycles in the kernel yielding, a core each, which
// is heat the thermal governor answers by clocking the whole chip down.
//
// The first few yields of a burst stay plain yields, so a wait that ends at once
// costs nothing extra. A thread that keeps coming back within a fraction of a
// millisecond is spinning, and gets a sleep of a few microseconds that grows to
// a cap. Measured at 60 fps on a cool phone, a 100 us cap cut CPU cycles by a
// fifth but cost about 6 fps, and 30 us after 20000 yields changed nothing.
//
// So the cap is chosen by what the frame can spare. PES17_YIELD_SLEEP_US (or
// files/yield_tuning) fixes it, 0 being plain yields always. Unset, the
// limited-FPS path uses plain yields: sleeping there can delay guest work and
// make a nominally stable frame rate feel slower. Automatic backoff is retained
// at the console rate only while the phone reports itself hot (SetYieldHeat),
// when every spinning core adds pressure while the clocks are already pulled down.
#include "../env.h"
#include "../frame_rate.h"
#include "../log.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <cstdio>
#include <sched.h>

namespace kernel
{
    constexpr uint32_t kAutoSleepUs = 100;

    inline std::atomic<bool>& YieldHeat()
    {
        static std::atomic<bool> hot{ false };
        return hot;
    }

    // The thermal listener: hot from THERMAL_STATUS_MODERATE (2) up.
    inline void SetYieldHeat(int thermalStatus)
    {
        YieldHeat().store(thermalStatus >= 2, std::memory_order_relaxed);
    }

    inline void YieldBackoff(uint32_t caller = 0)
    {
        using Clock = std::chrono::steady_clock;

        // Only these two guest return addresses belong to the worker job-queue
        // poll in sub_8361E9F8. Keep this opt-in: sleeping the main-thread or
        // timer yields changes input and clock cadence. The default is unchanged.
        static const uint32_t workerMaxSleepUs = [] {
            const uint32_t requested = uint32_t(env::Number("PES17_YIELD_WORKER_US", 0));
            const uint32_t cap = std::min(requested, 100u);
            if (cap)
                LOGI("yield: worker queue backoff enabled, up to %u us after 32 rapid yields", cap);
            return cap;
        }();
        if (workerMaxSleepUs &&
            (caller == 0x8361EB1Cu || caller == 0x8361ECA0u))
        {
            thread_local uint32_t workerSpins = 0;
            thread_local Clock::time_point workerLast{};
            const auto now = Clock::now();
            if (now - workerLast > std::chrono::microseconds(500)) workerSpins = 0;
            else if (workerSpins < 0xFFFFFFF0u) ++workerSpins;

            constexpr uint32_t kWorkerFreeYields = 32;
            if (workerSpins < kWorkerFreeYields)
            {
                sched_yield();
            }
            else
            {
                const uint64_t ramp = 2ull * (workerSpins - kWorkerFreeYields + 1);
                const uint32_t us = uint32_t(std::min<uint64_t>(workerMaxSleepUs, ramp));
                timespec wait{ 0, long(us) * 1000L };
                nanosleep(&wait, nullptr);
            }
            workerLast = Clock::now();
            return;
        }
        thread_local uint32_t spins = 0;
        thread_local Clock::time_point last{};
        // fixed: the cap was given; otherwise it follows the limit and the heat.
        struct Tuning { uint32_t maxSleepUs; uint32_t freeYields; bool fixed; bool limited; };
        static const Tuning tuning = [] {
            Tuning t{ uint32_t(env::Number("PES17_YIELD_SLEEP_US", 0)), uint32_t(env::Number("PES17_YIELD_SPINS", 32)),
                      env::Text("PES17_YIELD_SLEEP_US") != nullptr, false };
#ifdef PES17_ANDROID
            // files/yield_tuning "<sleep us> <free yields>" overrides, for measuring on the phone.
            if (std::FILE* f = std::fopen("/sdcard/Android/data/com.pes2017.recomp/files/yield_tuning", "r"))
            {
                unsigned a = 0, b = 0;
                if (std::fscanf(f, "%u %u", &a, &b) == 2) { t.maxSleepUs = a; t.freeYields = b; t.fixed = true; }
                std::fclose(f);
            }
#endif
            const uint32_t limit = frame_rate::Limit();
            t.limited = limit != 0 && limit < frame_rate::kConsole;
            LOGI("yield: %s", t.fixed ? "sleep cap fixed"
                                              : t.limited ? "plain yields at limited FPS"
                                                          : "sleeping in spins only while the phone is hot");
            return t;
        }();
        const uint32_t maxSleepUs = tuning.fixed ? tuning.maxSleepUs
                                  : (!tuning.limited && YieldHeat().load(std::memory_order_relaxed)) ? kAutoSleepUs : 0;
        const uint32_t kFreeYields = tuning.freeYields;

        if (maxSleepUs == 0) { sched_yield(); return; }
        const auto now = Clock::now();
        // Anything but a tight loop in between: it was not a spin.
        if (now - last > std::chrono::microseconds(500)) spins = 0;
        else if (spins < 0xFFFFFFF0u) ++spins;

        if (spins < kFreeYields)
        {
            sched_yield();
        }
        else
        {
            const uint32_t us = std::min(maxSleepUs, 10u * (spins - kFreeYields + 1));
            timespec wait{ 0, long(us) * 1000L };
            nanosleep(&wait, nullptr);
        }
        last = Clock::now();
    }
}
