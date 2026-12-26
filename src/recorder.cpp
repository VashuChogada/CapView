#include "recorder.h"
#include <algorithm>
#include <cstring>

namespace {

const size_t kMaxQueued = size_t(512) << 20;        // about 20 s: longer than any disk needs to wake up
const UINT64 kKeepFree = UINT64(2) << 30;           // stop before the drive is full
const LONGLONG kTick = 1000;                        // file times count in 0.1 ms
const LONGLONG kClusterTicks = 10000;               // a new cluster every second

// Just enough Matroska: elements are an ID, a size and the contents.
using Bytes = std::vector<BYTE>;

void PutBig(Bytes& b, UINT64 v, int bytes) {
    for (int i = bytes; i-- > 0;) b.push_back(BYTE(v >> (8 * i)));
}
void PutId(Bytes& b, UINT32 id) { PutBig(b, id, id > 0xFFFFFF ? 4 : id > 0xFFFF ? 3 : id > 0xFF ? 2 : 1); }
void PutHead(Bytes& b, UINT32 id, UINT64 size) {
    PutId(b, id);
    PutBig(b, size | (UINT64(1) << 56), 8);
}
void Put(Bytes& b, UINT32 id, const Bytes& contents) {
    PutHead(b, id, contents.size());
    b.insert(b.end(), contents.begin(), contents.end());
}
void PutUint(Bytes& b, UINT32 id, UINT64 v) {
    PutHead(b, id, 8);
    PutBig(b, v, 8);
}
void PutFloat(Bytes& b, UINT32 id, double v) {
    UINT64 raw;
    memcpy(&raw, &v, 8);
    PutUint(b, id, raw);
}
void PutText(Bytes& b, UINT32 id, const char* s) { Put(b, id, Bytes(s, s + strlen(s))); }

// Where to find things. Always the same size, so it can be filled in at the end.
Bytes SeekHead(UINT64 info, UINT64 tracks, UINT64 cues) {
    Bytes all;
    const std::pair<UINT32, UINT64> entries[] = {{0x1549A966, info}, {0x1654AE6B, tracks}, {0x1C53BB6B, cues}};
    for (auto& e : entries) {
        Bytes id, seek;
        PutId(id, e.first);
        Put(seek, 0x53AB, id);
        PutUint(seek, 0x53AC, e.second);
        Put(all, 0x4DBB, seek);
    }
    Bytes b;
    Put(b, 0x114D9B74, all);
    return b;
}

class File {
public:
    explicit File(const std::wstring& path)
        : h_(CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL,
                         nullptr)) {
        if (h_ == INVALID_HANDLE_VALUE) error_ = GetLastError();
    }
    ~File() {
        if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
    }
    void Write(const Bytes& b) {
        DWORD done = 0;
        if (!error_ && !WriteFile(h_, b.data(), DWORD(b.size()), &done, nullptr)) error_ = GetLastError();
        size_ += done;
    }
    void WriteAt(UINT64 at, const Bytes& b) {
        const UINT64 end = size_;
        Seek(at);
        Write(b);
        Seek(end);
        size_ = end;
    }
    UINT64 Size() const { return size_; }
    DWORD Error() const { return error_; }

private:
    void Seek(UINT64 to) {
        LARGE_INTEGER p;
        p.QuadPart = LONGLONG(to);
        if (!error_ && !SetFilePointerEx(h_, p, nullptr, FILE_BEGIN)) error_ = GetLastError();
    }
    HANDLE h_;
    UINT64 size_ = 0;
    DWORD error_ = 0;
};

UINT64 FreeSpace(const std::wstring& path) {
    ULARGE_INTEGER free{};
    return GetDiskFreeSpaceExW(path.substr(0, path.rfind(L'\\')).c_str(), &free, nullptr, nullptr) ? free.QuadPart
                                                                                                  : ~UINT64(0);
}

}  // namespace

void Recorder::Start(const std::wstring& path, DoneFn onDone) {
    Stop(true);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.clear();
        queued_ = 0;
        stopping_ = false;
        start_ = last_ = soundEnd_ = 0;
        bytes_ = 0;
        dropped_ = 0;
        width_ = height_ = 0;
        sound_ = latest_;
    }
    on_ = true;
    thread_ = std::thread(&Recorder::Run, this, path, std::move(onDone));
}

void Recorder::Stop(bool wait) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    changed_.notify_all();
    if (wait && thread_.joinable()) thread_.join();
}

Recorder::Status Recorder::GetStatus() {
    std::lock_guard<std::mutex> lock(mutex_);
    return {on_ && !stopping_, last_ / 1e7, bytes_};
}

void Recorder::AddPicture(const BYTE* jpeg, size_t size, UINT32 width, UINT32 height, double fps, bool bt709,
                          LONGLONG time) {
    if (!on_ || !size) return;
    Block b;
    b.data.assign(jpeg, jpeg + size);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) return;
        if (!width_) {  // the first one
            width_ = width;
            height_ = height;
            fps_ = fps;
            bt709_ = bt709;
            start_ = time;
        } else if (width != width_ || height != height_) {
            stopping_ = true;  // another resolution needs another file
            changed_.notify_all();
            return;
        }
        if (queued_ > kMaxQueued) {
            ++dropped_;
            return;
        }
        b.time = last_ = std::max(time - start_, start_ == time ? 0 : last_ + kTick);
        bytes_ += size;
        queued_ += size;
        queue_.push_back(std::move(b));
    }
    changed_.notify_all();
}

void Recorder::AddSound(const SoundFormat& format, const BYTE* data, UINT32 frames, LONGLONG time) {
    const size_t size = size_t(frames) * format.channels * format.bits / 8;
    std::lock_guard<std::mutex> lock(mutex_);
    latest_ = format;
    if (!on_ || stopping_ || !width_ || !size || !(format == sound_) || queued_ > kMaxQueued) return;
    Block b;
    b.sound = true;
    b.time = time ? time - start_ : soundEnd_;
    soundEnd_ = b.time + LONGLONG(frames) * 10000000 / format.rate;
    if (b.time < 0) return;  // from before the first picture
    if (data) b.data.assign(data, data + size);
    else b.data.assign(size, 0);
    bytes_ += size;
    queued_ += size;
    queue_.push_back(std::move(b));
}

void Recorder::Run(std::wstring path, DoneFn onDone) {
    File file(path);
    UINT64 segment = 0, info = 0, tracks = 0, duration = 0;  // where they are in the file
    Bytes cluster, cues;
    LONGLONG clusterTime = -1, end = 0;
    UINT64 pictures = 0, checkAt = 0;
    bool full = false;

    auto header = [&](UINT32 width, UINT32 height, double fps, bool bt709, const SoundFormat& sound) {
        Bytes b, e;
        PutUint(e, 0x4286, 1);
        PutUint(e, 0x42F7, 1);
        PutUint(e, 0x42F2, 4);
        PutUint(e, 0x42F3, 8);
        PutText(e, 0x4282, "matroska");
        PutUint(e, 0x4287, 4);
        PutUint(e, 0x4285, 2);
        Put(b, 0x1A45DFA3, e);
        PutId(b, 0x18538067);
        PutBig(b, 0x01FFFFFFFFFFFFFF, 8);  // size unknown until the end; still plays if we never get there
        segment = b.size();
        // Room for the SeekHead: an element that says "skip me".
        const size_t room = SeekHead(0, 0, 0).size();
        PutHead(b, 0xEC, room - 9);
        b.resize(segment + room);

        info = b.size();
        e.clear();
        PutUint(e, 0x2AD7B1, UINT64(kTick) * 100);
        PutText(e, 0x4D80, "CapView");
        PutText(e, 0x5741, "CapView " CAPVIEW_VERSION_STR);
        PutFloat(e, 0x4489, 0);
        Put(b, 0x1549A966, e);
        duration = b.size() - 8;

        tracks = b.size();
        Bytes all, t, v;
        PutUint(t, 0xD7, 1);
        PutUint(t, 0x73C5, 1);
        PutUint(t, 0x83, 1);
        PutUint(t, 0x9C, 0);
        PutText(t, 0x86, "V_MJPEG");
        if (fps > 1) PutUint(t, 0x23E383, UINT64(1e9 / fps + 0.5));
        PutUint(v, 0xB0, width);
        PutUint(v, 0xBA, height);
        if (bt709) {  // players would take a JPEG for BT.601
            Bytes c;
            PutUint(c, 0x55B1, 1);
            PutUint(c, 0x55B9, 2);  // full range
            Put(v, 0x55B0, c);
        }
        Put(t, 0xE0, v);
        Put(all, 0xAE, t);
        if (sound.rate) {
            Bytes a;
            t.clear();
            PutUint(t, 0xD7, 2);
            PutUint(t, 0x73C5, 2);
            PutUint(t, 0x83, 2);
            PutUint(t, 0x9C, 0);
            PutText(t, 0x86, sound.isFloat ? "A_PCM/FLOAT/IEEE" : "A_PCM/INT/LIT");
            PutFloat(a, 0xB5, sound.rate);
            PutUint(a, 0x9F, sound.channels);
            PutUint(a, 0x6264, sound.bits);
            Put(t, 0xE1, a);
            Put(all, 0xAE, t);
        }
        Put(b, 0x1654AE6B, all);
        file.Write(b);
    };
    auto writeCluster = [&] {
        if (cluster.empty()) return;
        Bytes where, point, head;
        PutUint(where, 0xF7, 1);
        PutUint(where, 0xF1, file.Size() - segment);
        PutUint(point, 0xB3, UINT64(clusterTime));
        Put(point, 0xB7, where);
        Put(cues, 0xBB, point);
        PutHead(head, 0x1F43B675, cluster.size());
        file.Write(head);
        file.Write(cluster);
        cluster.clear();
    };

    for (;;) {
        std::deque<Block> blocks;
        bool last;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            changed_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
            blocks.swap(queue_);
            queued_ = 0;
            last = stopping_;
            if (!segment && width_) header(width_, height_, fps_, bt709_, sound_);
        }
        for (const Block& b : blocks) {
            const LONGLONG t = b.time / kTick;
            // Start a cluster with a picture, so players can jump to it.
            if (clusterTime < 0 || (!b.sound && t - clusterTime >= kClusterTicks) || t - clusterTime > 30000) {
                writeCluster();
                clusterTime = t;
                cluster.reserve(size_t(40) << 20);
                PutUint(cluster, 0xE7, UINT64(t));
            }
            PutHead(cluster, 0xA3, b.data.size() + 4);
            cluster.push_back(b.sound ? 0x82 : 0x81);  // track number
            PutBig(cluster, UINT64(t - clusterTime) & 0xFFFF, 2);
            cluster.push_back(0x80);  // a picture that needs no other
            cluster.insert(cluster.end(), b.data.begin(), b.data.end());
            end = std::max(end, t);
            pictures += !b.sound;
        }
        if (file.Size() >= checkAt) {  // every 100 MB or so
            checkAt = file.Size() + (UINT64(100) << 20);
            full = FreeSpace(path) < kKeepFree;
        }
        if (last || full || file.Error()) break;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;  // nothing more, please
        queue_.clear();
    }
    writeCluster();
    if (segment) {
        const UINT64 cuesAt = file.Size();
        Bytes b;
        Put(b, 0x1C53BB6B, cues);
        file.Write(b);
        file.WriteAt(segment, SeekHead(info - segment, tracks - segment, cuesAt - segment));
        b.clear();
        PutFloat(b, 0x4489, double(end));
        file.WriteAt(duration, Bytes(b.end() - 8, b.end()));
        b.clear();
        PutBig(b, (file.Size() - segment) | (UINT64(1) << 56), 8);
        file.WriteAt(segment - 8, b);
    }

    if (!segment && !file.Error()) DeleteFileW(path.c_str());  // never got a picture
    const int seconds = int(end * kTick / 10000000);
    const double gb = file.Size() / double(1 << 30);
    Log(L"recording: %s, %llu pictures, %d s, %.2f GB, %u dropped, error %lu", path.c_str(), pictures, seconds, gb,
        dropped_, file.Error());
    wchar_t message[160];
    if (file.Error() || !segment)
        swprintf_s(message, L"Recording failed (see log)");
    else
        swprintf_s(message, L"%sRecording saved to Videos › CapView  (%d:%02d, %.1f GB)",
                   full ? L"The drive is almost full. " : L"", seconds / 60, seconds % 60, gb);
    on_ = false;
    onDone(message);
}
