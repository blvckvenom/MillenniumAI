#pragma once

#include <atomic>
#include <cstddef>

// A read-only handle on the flag that tells a scan to stop. A query reads its
// worker's flag, which is atomic because the timeout thread, a cancel request
// and the shutdown write it while the worker runs; a scan that nothing can
// interrupt passes a local bool only its own thread sees. An empty handle
// compares equal to nullptr, which iterators use as their empty state.
class InterruptionFlag {
public:
    InterruptionFlag() noexcept = default;

    InterruptionFlag(std::nullptr_t) noexcept { }

    InterruptionFlag(const std::atomic<bool>* shared) noexcept :
        shared(shared)
    { }

    InterruptionFlag(const bool* local) noexcept :
        local(local)
    { }

    bool operator*() const noexcept
    {
        return shared != nullptr ? shared->load(std::memory_order_relaxed) : *local;
    }

    bool operator==(std::nullptr_t) const noexcept
    {
        return shared == nullptr && local == nullptr;
    }

    bool operator!=(std::nullptr_t) const noexcept
    {
        return !(*this == nullptr);
    }

private:
    const std::atomic<bool>* shared = nullptr;
    const bool* local = nullptr;
};
