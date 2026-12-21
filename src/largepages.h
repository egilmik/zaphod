#ifndef LARGEPAGES_H
#define LARGEPAGES_H

// Allocation for the engine's big tables (transposition table, history,
// network, magic attack tables, ...). They are read at random, so with 4 KiB
// pages a lot of those reads miss the TLB as well as the cache. Memory from
// here is aligned to 2 MiB and, on Linux, marked for transparent huge pages,
// which the kernel then backs with 2 MiB pages where it can.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

#if defined(__linux__)
    #include <sys/mman.h>
#endif
#if defined(_WIN32)
    #include <malloc.h>
#endif

namespace LargePages {

    constexpr size_t PAGE = size_t(2) << 20;

    // Zeroed memory, at least `bytes` long and aligned to PAGE.
    inline void* allocate(size_t bytes) {
        const size_t rounded = (bytes + PAGE - 1) & ~(PAGE - 1);
#if defined(_WIN32)
        void* p = _aligned_malloc(rounded, PAGE);
#else
        void* p = std::aligned_alloc(PAGE, rounded);
#endif
        if (!p) throw std::bad_alloc();
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        madvise(p, rounded, MADV_HUGEPAGE);
#endif
        std::memset(p, 0, rounded);
        return p;
    }

    inline void release(void* p) noexcept {
#if defined(_WIN32)
        _aligned_free(p);
#else
        std::free(p);
#endif
    }

    template <class T>
    struct Deleter {
        void operator()(T* p) const noexcept {
            if (!p) return;
            p->~T();
            release(p);
        }
    };

    // Arrays are limited to types without a destructor to run, so the
    // deleter needs no element count.
    template <class T>
    struct ArrayDeleter {
        static_assert(std::is_trivially_destructible_v<T>);
        void operator()(T* p) const noexcept { release(p); }
    };

    template <class T>
    using Ptr = std::unique_ptr<T, Deleter<T>>;

    template <class T>
    using ArrayPtr = std::unique_ptr<T[], ArrayDeleter<T>>;

    template <class T, class... Args>
    Ptr<T> make(Args&&... args) {
        void* memory = allocate(sizeof(T));
        return Ptr<T>(new (memory) T(std::forward<Args>(args)...));
    }

    // count value initialized elements.
    template <class T>
    ArrayPtr<T> makeArray(size_t count) {
        T* p = static_cast<T*>(allocate(sizeof(T) * count));
        for (size_t i = 0; i < count; ++i) {
            new (p + i) T();
        }
        return ArrayPtr<T>(p);
    }
}

#endif
