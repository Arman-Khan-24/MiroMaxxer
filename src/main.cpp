#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

enum class SlotState { Empty, Reading, Ready, Processing };

struct Slot {
    std::vector<std::uint8_t> bytes;
    SlotState state{SlotState::Empty};
    std::uint64_t offset{0};
    std::size_t length{0};
};

struct Shared {
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<Slot> slots;
    std::deque<int> ready;
    bool producer_done{false};
    bool failed{false};
    std::string error;
    std::atomic<std::uint64_t> bytes_read{0};
    std::atomic<std::uint64_t> bytes_processed{0};
    std::atomic<std::uint64_t> checksum{0};
};

[[noreturn]] void usage(const char* name) {
    std::cerr << "Usage: " << name << " <file> [block_mib=16] [workers=2] [work_passes=1]\n"
              << "  Streams a file through workers + 1 bounded buffers while worker threads process each block.\n"
              << "  work_passes controls a synthetic quantized-dot-product workload; it is not model inference.\n";
    std::exit(2);
}

std::uint64_t parse_positive(const char* s, const char* label) {
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (errno || end == s || *end != '\0' || v == 0) {
        throw std::runtime_error(std::string("invalid ") + label + ": " + s);
    }
    return static_cast<std::uint64_t>(v);
}

void pread_fully(int fd, std::uint8_t* dst, std::size_t length, std::uint64_t offset) {
    std::size_t done = 0;
    while (done < length) {
        const ssize_t n = ::pread(fd, dst + done, length - done,
                                  static_cast<off_t>(offset + done));
        if (n == 0) throw std::runtime_error("unexpected EOF while reading input file");
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno));
        }
        done += static_cast<std::size_t>(n);
    }
}

// Synthetic integer dot product over signed 8-bit values. It gives the worker
// threads deterministic CPU work without pretending to be a real LLM kernel.
std::uint64_t process_block(const std::uint8_t* data, std::size_t length,
                            std::uint64_t offset, unsigned passes) {
    std::array<std::int8_t, 256> input{};
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<std::int8_t>(static_cast<int>((i * 37U + 11U) % 127U) - 63);
    }

    std::int64_t total = 0;
    for (unsigned pass = 0; pass < passes; ++pass) {
        std::int64_t partial = 0;
        for (std::size_t i = 0; i < length; ++i) {
            const auto weight = static_cast<std::int8_t>(data[i]);
            const auto activation = input[(i + static_cast<std::size_t>(offset)) & 255U];
            partial += static_cast<std::int32_t>(weight) * static_cast<std::int32_t>(activation);
        }
        total ^= (partial + static_cast<std::int64_t>(pass) * 0x9e3779b1LL);
    }
    return static_cast<std::uint64_t>(total);
}

void set_failure(Shared& s, const std::string& message) {
    {
        std::lock_guard lock(s.mutex);
        s.failed = true;
        s.error = message;
        s.producer_done = true;
    }
    s.cv.notify_all();
}

void producer(int fd, std::uint64_t file_size, std::size_t block_size, Shared& s) {
    std::uint64_t offset = 0;
    try {
        while (offset < file_size) {
            int slot_index = -1;
            {
                std::unique_lock lock(s.mutex);
                s.cv.wait(lock, [&] {
                    return s.failed || std::any_of(s.slots.begin(), s.slots.end(),
                        [](const Slot& slot) { return slot.state == SlotState::Empty; });
                });
                if (s.failed) break;
                for (std::size_t i = 0; i < s.slots.size(); ++i) {
                    if (s.slots[i].state == SlotState::Empty) {
                        slot_index = static_cast<int>(i);
                        s.slots[i].state = SlotState::Reading;
                        break;
                    }
                }
            }
            if (slot_index < 0) continue;

            Slot& slot = s.slots[static_cast<std::size_t>(slot_index)];
            const std::size_t amount = static_cast<std::size_t>(
                std::min<std::uint64_t>(block_size, file_size - offset));
            pread_fully(fd, slot.bytes.data(), amount, offset);
            slot.offset = offset;
            slot.length = amount;

            {
                std::lock_guard lock(s.mutex);
                slot.state = SlotState::Ready;
                s.ready.push_back(slot_index);
                s.bytes_read.fetch_add(amount, std::memory_order_relaxed);
            }
            offset += amount;
            s.cv.notify_all();
        }
    } catch (const std::exception& e) {
        set_failure(s, e.what());
    }
    {
        std::lock_guard lock(s.mutex);
        s.producer_done = true;
    }
    s.cv.notify_all();
}

void consumer(int fd, Shared& s, unsigned passes) {
    for (;;) {
        int slot_index = -1;
        {
            std::unique_lock lock(s.mutex);
            s.cv.wait(lock, [&] { return s.failed || !s.ready.empty() || s.producer_done; });
            if (s.failed) return;
            if (s.ready.empty()) {
                if (s.producer_done || s.failed) return;
                continue;
            }
            slot_index = s.ready.front();
            s.ready.pop_front();
            s.slots[static_cast<std::size_t>(slot_index)].state = SlotState::Processing;
        }

        Slot& slot = s.slots[static_cast<std::size_t>(slot_index)];
        const std::uint64_t sum = process_block(slot.bytes.data(), slot.length, slot.offset, passes);
        s.checksum.fetch_xor(sum, std::memory_order_relaxed);
        s.bytes_processed.fetch_add(slot.length, std::memory_order_relaxed);
        // Best-effort page-cache eviction after this block has been consumed.
        // This keeps repeated long streams from retaining the whole model in cache.
        (void)::posix_fadvise(fd, static_cast<off_t>(slot.offset),
                              static_cast<off_t>(slot.length), POSIX_FADV_DONTNEED);

        {
            std::lock_guard lock(s.mutex);
            slot.length = 0;
            slot.state = SlotState::Empty;
        }
        s.cv.notify_all();
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 5) usage(argv[0]);

    try {
        const std::string path = argv[1];
        const std::uint64_t block_mib = argc >= 3 ? parse_positive(argv[2], "block_mib") : 16;
        const std::uint64_t worker_count = argc >= 4 ? parse_positive(argv[3], "workers") : 2;
        const std::uint64_t passes64 = argc >= 5 ? parse_positive(argv[4], "work_passes") : 1;
        if (block_mib > 256) throw std::runtime_error("block_mib must be <= 256");
        if (worker_count > 16) throw std::runtime_error("workers must be <= 16");
        const std::uint64_t slot_count = worker_count + 1; // one slot per worker + one I/O prefetch slot
        if (block_mib * slot_count > 256)
            throw std::runtime_error("total staging buffers exceed 256 MiB; reduce block_mib or workers");
        if (passes64 > 100) throw std::runtime_error("work_passes must be <= 100");

        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error(std::string("cannot open input: ") + std::strerror(errno));
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            ::close(fd);
            throw std::runtime_error("input must be a regular file");
        }
        if (st.st_size < 0) {
            ::close(fd);
            throw std::runtime_error("invalid file size");
        }

        const auto file_size = static_cast<std::uint64_t>(st.st_size);
        const std::size_t block_size = static_cast<std::size_t>(block_mib * 1024ULL * 1024ULL);
        Shared shared;
        shared.slots.resize(static_cast<std::size_t>(slot_count));
        for (auto& slot : shared.slots) slot.bytes.resize(block_size);
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);

        std::cout << "MicroMaxxer streaming prototype v0.1\n"
                  << "Input: " << path << "\n"
                  << "File size: " << std::fixed << std::setprecision(2)
                  << (static_cast<double>(file_size) / (1024.0 * 1024.0)) << " MiB\n"
                  << "Block size: " << block_mib << " MiB x " << slot_count << " staging buffers\n"
                  << "Workers: " << worker_count << "\n"
                  << "Synthetic compute passes: " << passes64 << "\n"
                  << "Bounded payload buffer memory: " << (slot_count * block_mib) << " MiB\n"
                  << "Starting...\n";

        const auto start = Clock::now();
        std::thread io_thread;
        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(worker_count));
        try {
            io_thread = std::thread(producer, fd, file_size, block_size, std::ref(shared));
            for (std::uint64_t i = 0; i < worker_count; ++i)
                workers.emplace_back(consumer, fd, std::ref(shared), static_cast<unsigned>(passes64));
        } catch (...) {
            set_failure(shared, "thread startup failed");
            if (io_thread.joinable()) io_thread.join();
            for (auto& worker : workers) worker.join();
            ::close(fd);
            throw;
        }

        io_thread.join();
        for (auto& worker : workers) worker.join();
        const auto end = Clock::now();
        ::close(fd);

        if (shared.failed) throw std::runtime_error(shared.error);
        const double seconds = std::chrono::duration<double>(end - start).count();
        const double mib = static_cast<double>(shared.bytes_processed.load()) / (1024.0 * 1024.0);
        const double throughput = seconds > 0.0 ? mib / seconds : 0.0;

        std::cout << "\nResults\n"
                  << "Bytes read: " << shared.bytes_read.load() << "\n"
                  << "Bytes processed: " << shared.bytes_processed.load() << "\n"
                  << "Elapsed: " << seconds << " s\n"
                  << "End-to-end throughput: " << throughput << " MiB/s\n"
                  << "Checksum: 0x" << std::hex << shared.checksum.load() << std::dec << "\n"
                  << "Note: this validates bounded streaming + scheduling, not LLM tokens/s.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
