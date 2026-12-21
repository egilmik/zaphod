#ifndef TTABLE_H
#define TTABLE_H

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>
#include <array>
#include <bit>
#include <cstddef>
#include <cstring>
#include <thread>
#include <cstdlib>
#include <new>
#include <type_traits>
#if defined(__linux__)
    #include <sys/mman.h>
#endif
#if defined(_WIN32)
    #include <malloc.h>
#endif
#if !defined(__GNUC__) && !defined(__clang__)
    #include <xmmintrin.h>
#endif
#include <algorithm>
#include "move.h"

#if defined _MSC_VER
    #include <__msvc_int128.hpp>
    using u128 = std::_Unsigned128;
#else
    using u128 = unsigned __int128;
#endif

enum TType : uint8_t { 
    NO_TYPE = 0,
    EXACT = 1,
    UPPER = 2,
    LOWER = 3 };

struct TTEntry {
    uint64_t key = 0;
    int16_t  score = 0;
    int16_t staticEval = 0;
    int8_t depth = 0;
    bool pv = false;
    TType    type = NO_TYPE;
    Move     move{};
    uint16_t age;
};



class TTable {
public:
    explicit TTable(size_t sizeMB) {
        setSize(sizeMB);
    }

    void setSize(size_t sizeMB) {
        // choose power-of-two bucket count
        uint64_t bytes = uint64_t(sizeMB) * (1ull << 20);
        uint64_t size = bytes / sizeof(Bucket);
        if (size < 1024) size = 1024;
        nrOfBuckets = size;
        if (nrOfBuckets == 0) nrOfBuckets = 1024;   // safety in case sizeMB==0
        table.reset(allocateBuckets(nrOfBuckets));
        // Past this many written buckets a full clear is cheaper than
        // walking the list.
        maxDirty = std::max<uint64_t>(1024, nrOfBuckets / 16);
        dirty.clear();
        dirty.shrink_to_fit();
        dirty.reserve(std::min<uint64_t>(maxDirty, 1 << 16));
        dirtyOverflow = true;
        occupancyWords = ((nrOfBuckets >> OCCUPANCY_SHIFT) + 64) / 64;
        occupancy.reset(new uint64_t[occupancyWords]());
        clear();
    }

    void prefetch(uint64_t key) const noexcept {
        const uint64_t i = index(key);
        // Nothing to fetch from a bucket that has never been written.
        if (!isOccupied(i)) return;
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&table[i], 0, 0);
#else
        _mm_prefetch(reinterpret_cast<const char*>(&table[i]), _MM_HINT_T0);
#endif
    }

    // For a position that will be stored: fetch its bucket whether or not
    // it has been written.
    void prefetchForStore(uint64_t key) const noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&table[index(key)], 1);
#else
        _mm_prefetch(reinterpret_cast<const char*>(&table[index(key)]), _MM_HINT_T0);
#endif
    }

    TTable(const TTable&) = delete;
    TTable& operator=(const TTable&) = delete;

    void clear() noexcept {
        if (dirtyOverflow) {
            clearAll();
            std::memset(occupancy.get(), 0, occupancyWords * sizeof(uint64_t));
        }
        else {
            // Only the buckets written since the last clear can hold
            // anything, the rest are still zero.
            for (uint64_t i : dirty) {
                table[i] = Bucket{};
                occupancy[(i >> OCCUPANCY_SHIFT) / 64] = 0;
            }
        }
        dirty.clear();
        dirtyOverflow = false;
        tableAge = 0;
    }

    TTEntry probe(uint64_t key) const noexcept {
        auto packedKey = packKey(key);
        const uint64_t i = index(key);
        TTEntry entry{};

        // A bucket that has never been written is all zero and holds no
        // entry. The occupancy bits are small enough to stay in cache, the
        // table is not, so this saves a trip to memory for most probes of
        // positions that were never stored.
        if (!isOccupied(i)) {
            return entry;
        }

        const Bucket& entries = table[i];

        for (const auto internal : entries.entries) {
            if (internal.shortKey == packedKey) {
                entry.key = key;
                entry.score = internal.score;
                entry.staticEval = internal.staticEval;
                entry.move = internal.move;
                entry.depth = internal.depth;
                entry.pv = internal.pv();
                entry.type = internal.type();

                break;
            }
        }

        return entry;
    }

    void put(uint64_t key, int score, int staticEval, int depth, Move move, TType type, bool pv);

    void age() {
        tableAge = (tableAge + 1) % (1 << InternalEntry::ageBits); 
    }

    uint32_t packKey(uint64_t key) const {
        return static_cast<uint32_t>(key);
    }

private:
    // Zero the whole table, split over the available hardware threads since
    // a large clear is bound by memory bandwidth, which one core cannot
    // saturate.
    void clearAll() noexcept {
        const size_t bytes = nrOfBuckets * sizeof(Bucket);
        char* base = reinterpret_cast<char*>(table.get());
        unsigned threadCount = std::max(1u, std::thread::hardware_concurrency());
        constexpr size_t minBytesPerThread = size_t(16) << 20;
        threadCount = static_cast<unsigned>(std::min<size_t>(threadCount, std::max<size_t>(1, bytes / minBytesPerThread)));

        if (threadCount <= 1) {
            std::memset(base, 0, bytes);
            return;
        }

        const size_t chunk = (bytes / threadCount + 63) & ~size_t(63);
        std::vector<std::thread> workers;
        workers.reserve(threadCount - 1);
        for (unsigned t = 1; t < threadCount; t++) {
            const size_t begin = std::min(bytes, chunk * t);
            const size_t end = std::min(bytes, begin + chunk);
            workers.emplace_back([=] { std::memset(base + begin, 0, end - begin); });
        }
        std::memset(base, 0, std::min(bytes, chunk));
        for (auto& w : workers) w.join();
    }

    // One bit per group of 1 << OCCUPANCY_SHIFT buckets, set once any
    // bucket in the group is written. Cleared together with the table.
    static constexpr int OCCUPANCY_SHIFT = 3;

    bool isOccupied(uint64_t bucketIndex) const noexcept {
        const uint64_t group = bucketIndex >> OCCUPANCY_SHIFT;
        return (occupancy[group / 64] >> (group % 64)) & 1;
    }

    void setOccupied(uint64_t bucketIndex) noexcept {
        const uint64_t group = bucketIndex >> OCCUPANCY_SHIFT;
        occupancy[group / 64] |= uint64_t(1) << (group % 64);
    }

    // Called before a bucket is written. Remembers buckets going from all
    // zero to written, so clear() can zero just those.
    inline void markDirty(uint64_t bucketIndex, const void* bucket) noexcept {
        if (dirtyOverflow) return;
        uint64_t words[sizeof(Bucket) / sizeof(uint64_t)];
        std::memcpy(words, bucket, sizeof(words));
        uint64_t any = 0;
        for (uint64_t w : words) any |= w;
        if (any) return;
        if (dirty.size() >= maxDirty) {
            dirtyOverflow = true;
            return;
        }
        dirty.push_back(bucketIndex);
    }

    inline uint64_t index(uint64_t key) const noexcept { 
        return static_cast<uint64_t>((static_cast<u128>(key) * static_cast<u128>(nrOfBuckets)) >> 64);
    }

    struct InternalEntry {
        static constexpr uint32_t ageBits = 5;
        static constexpr uint32_t ageCycle = 1 << ageBits;
        static constexpr uint32_t ageMask = ageCycle - 1;

        uint32_t shortKey;
        int16_t score;
        int16_t staticEval;
        Move move;
        uint8_t depth;
        uint8_t agePVType;

        uint32_t age() const {
            return static_cast<uint32_t>(agePVType >> 3);
        }
        
        bool pv() const {
            return (static_cast<uint32_t>(agePVType >> 2) & 1) != 0;
        }

        TType type() const {
            return static_cast<TType>(agePVType & 0x3);
        }

        void setAgePVType(uint32_t age, bool pv, TType type) {
            agePVType = (age << 3) | (static_cast<uint32_t>(pv) << 2) | static_cast<uint32_t>(type);
        }

    };

    struct alignas(32) Bucket {
        static constexpr uint8_t size = 3;
        std::array<InternalEntry, size> entries{};
        std::array < uint8_t, std::bit_ceil(sizeof(InternalEntry)* size) - sizeof(InternalEntry) * size> padding{};

    };
    // Buckets are allocated raw and cleared with memset.
    static_assert(std::is_trivially_copyable_v<Bucket>);
    static_assert(sizeof(Bucket) % sizeof(uint64_t) == 0);


    // The table is probed at random, so with 4 KiB pages nearly every probe
    // misses the TLB as well as the cache. Large pages, where the OS offers
    // them, make that a lot cheaper.
    static constexpr size_t LARGE_PAGE = size_t(2) << 20;

    struct BucketDeleter {
        void operator()(Bucket* p) const noexcept {
#if defined(_WIN32)
            _aligned_free(p);
#else
            std::free(p);
#endif
        }
    };

    static Bucket* allocateBuckets(uint64_t count) {
        size_t bytes = count * sizeof(Bucket);
        size_t rounded = (bytes + LARGE_PAGE - 1) & ~(LARGE_PAGE - 1);
#if defined(_WIN32)
        void* p = _aligned_malloc(rounded, LARGE_PAGE);
#else
        void* p = std::aligned_alloc(LARGE_PAGE, rounded);
#endif
        if (!p) throw std::bad_alloc();
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        madvise(p, rounded, MADV_HUGEPAGE);
#endif
        // Every member of Bucket is zero in its default state, clear() takes
        // care of that.
        return static_cast<Bucket*>(p);
    }

    std::unique_ptr<Bucket[], BucketDeleter> table;
    uint64_t nrOfBuckets = 0;
    std::vector<uint64_t> dirty;
    std::unique_ptr<uint64_t[]> occupancy;
    uint64_t occupancyWords = 0;
    uint64_t maxDirty = 0;
    bool dirtyOverflow = true;
    uint32_t tableAge = 0;
};

#endif // TTABLE_H
