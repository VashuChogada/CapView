#pragma once
#include "common.h"
#include <thread>
#include <mutex>
#include <atomic>
#include <deque>
#include <condition_variable>

struct SoundFormat {
    UINT32 rate = 0, channels = 0, bits = 0;  // rate 0 = none
    bool isFloat = false;
    bool operator==(const SoundFormat& o) const {
        return rate == o.rate && channels == o.channels && bits == o.bits && isFloat == o.isFloat;
    }
};

// Records what the capture card sends, exactly as it sends it: its own JPEG
// pictures and its sound, in a Matroska (.mkv) file. No quality is lost and it
// costs next to no CPU, but a minute takes more than a gigabyte.
// A thread of its own does the writing, so a slow disk can't disturb the picture.
class Recorder {
public:
    using DoneFn = std::function<void(const std::wstring& message)>;
    struct Status {
        bool on = false;
        double seconds = 0;
        UINT64 bytes = 0;
    };

    ~Recorder() { Stop(true); }
    void Start(const std::wstring& path, DoneFn onDone);  // onDone is called from the writing thread
    void Stop(bool wait);
    Status GetStatus();

    // Can be called at any time, from any thread. Times are in 100 ns, on the
    // clock of QueryPerformanceCounter.
    void AddPicture(const BYTE* jpeg, size_t size, UINT32 width, UINT32 height, double fps, bool bt709, LONGLONG time);
    void AddSound(const SoundFormat& format, const BYTE* data, UINT32 frames, LONGLONG time);  // null = silence

private:
    struct Block {
        std::vector<BYTE> data;
        LONGLONG time = 0;  // since the first picture
        bool sound = false;
    };
    void Run(std::wstring path, DoneFn onDone);

    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::atomic<bool> on_{false};
    // All below: guarded by mutex_.
    std::deque<Block> queue_;
    size_t queued_ = 0;  // bytes
    bool stopping_ = false;
    LONGLONG start_ = 0, last_ = 0, soundEnd_ = 0;
    UINT64 bytes_ = 0;
    UINT dropped_ = 0;
    UINT32 width_ = 0, height_ = 0;
    double fps_ = 0;
    bool bt709_ = false;
    SoundFormat sound_, latest_;  // of this recording, and what is coming in now
};
