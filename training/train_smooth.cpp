// Teaches the smooth motion network how far to lean towards either frame, for
// every 4x4 pixels. Called by train_smooth.py:
//
//   train_smooth <out> <strides, like 1,2,1> <minutes> <seed> [start]
//
// all.features holds what the network sees (270 x 480 x 16 half floats per
// picture), all.targets how wrong each answer would be (3 floats: leaning w
// towards the newer frame costs w*w*x - 2*w*y + z). Weights are stored as
// [9 taps][in][out], then the biases, layer by layer. Needs AVX2.
#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

using Floats = std::vector<float>;
constexpr int H = 270, W = 480, kSeen = 16, kChannels = 8;  // as in the shader
constexpr int kPatch = 40;       // cells learned from at once, square
constexpr int kPerThread = 3;    // patches per thread and step
constexpr float kLeak = 0.1f;

struct Layer {
    int in, out, stride;
    Floats w, b;  // one register of 8 outputs per input; the last layer uses only the first
    size_t Taps() const { return size_t(9) * in; }
};
struct Grad {
    Floats w, b;
};

static void Fail(const std::string& what) {
    fprintf(stderr, "%s\n", what.c_str());
    exit(1);
}

static const void* MapFile(const char* path, size_t& bytes) {
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    LARGE_INTEGER size{};
    if (f == INVALID_HANDLE_VALUE || !GetFileSizeEx(f, &size) || !size.QuadPart) Fail(std::string("can't read ") + path);
    bytes = size_t(size.QuadPart);
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    const void* p = m ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (!p) Fail(std::string("can't map ") + path);
    return p;
}

// x: n * n cells -> z: smaller by the stride on every side.
static void Forward(const Layer& l, const Floats& x, int n, Floats& z) {
    const int m = n - 2 * l.stride;
    z.resize(size_t(m) * m * 8);
    for (int y = 0; y < m; ++y)
        for (int k = 0; k < m; ++k) {
            __m256 sum = _mm256_loadu_ps(l.b.data());
            for (int t = 0; t < 9; ++t) {
                const float* s = &x[(size_t(y + t / 3 * l.stride) * n + k + t % 3 * l.stride) * l.in];
                const float* w = &l.w[size_t(t) * l.in * 8];
                for (int c = 0; c < l.in; ++c)
                    sum = _mm256_fmadd_ps(_mm256_broadcast_ss(s + c), _mm256_loadu_ps(w + c * 8), sum);
            }
            _mm256_storeu_ps(&z[(size_t(y) * m + k) * 8], sum);
        }
}

// g: how the error changes with each output. Adds to grad; back (unless null) gets the same for the inputs.
static void Backward(const Layer& l, const Floats& x, int n, const Floats& g, Floats* back, Grad& grad) {
    const int m = n - 2 * l.stride;
    if (back) back->assign(size_t(n) * n * l.in, 0.f);
    for (int y = 0; y < m; ++y)
        for (int k = 0; k < m; ++k) {
            const __m256 r = _mm256_loadu_ps(&g[(size_t(y) * m + k) * 8]);
            _mm256_storeu_ps(grad.b.data(), _mm256_add_ps(_mm256_loadu_ps(grad.b.data()), r));
            for (int t = 0; t < 9; ++t) {
                const size_t p = (size_t(y + t / 3 * l.stride) * n + k + t % 3 * l.stride) * l.in;
                const float* w = &l.w[size_t(t) * l.in * 8];
                float* gw = &grad.w[size_t(t) * l.in * 8];
                for (int c = 0; c < l.in; ++c) {
                    _mm256_storeu_ps(gw + c * 8, _mm256_fmadd_ps(_mm256_broadcast_ss(&x[p + c]), r, _mm256_loadu_ps(gw + c * 8)));
                    if (back) {
                        const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(w + c * 8), r);
                        const __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                        const __m128 q = _mm_add_ps(h, _mm_movehl_ps(h, h));
                        (*back)[p + c] += _mm_cvtss_f32(_mm_add_ss(q, _mm_shuffle_ps(q, q, 1)));
                    }
                }
            }
        }
}

struct Patch {
    Floats seen, cost, guess;  // guess: what the network corrects, as in the shader
};

// Cuts out a patch, sometimes mirrored, sometimes with the two frames swapped.
static void Cut(const unsigned short* features, const float* targets, size_t image, int y0, int x0, int margin, int flips,
                Patch& p) {
    const int n = kPatch + 2 * margin;
    p.seen.resize(size_t(n) * n * kSeen);
    p.cost.resize(size_t(kPatch) * kPatch * 3);
    p.guess.resize(size_t(kPatch) * kPatch);
    const bool swap = flips & 4;
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            const int sy = y0 - margin + (flips & 1 ? n - 1 - y : y), sx = x0 - margin + (flips & 2 ? n - 1 - x : x);
            const size_t cell = (image * H + sy) * W + sx;
            float* f = &p.seen[(size_t(y) * n + x) * kSeen];
            for (int i = 0; i < kSeen; i += 8)
                _mm256_storeu_ps(f + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&features[cell * kSeen + i]))));
            if (swap) {  // see CSLook in framegen.hlsl for what is what
                for (int i = 0; i < 3; ++i) std::swap(f[i], f[i + 3]);
                f[7] = -f[7];
                std::swap(f[9], f[10]);
                std::swap(f[11], f[12]);
                f[15] = -f[15];
            }
            const int py = y - margin, px = x - margin;
            if (py < 0 || px < 0 || py >= kPatch || px >= kPatch) continue;
            const float* s = &targets[cell * 3];
            float* c = &p.cost[(size_t(py) * kPatch + px) * 3];
            c[0] = s[0];
            c[1] = swap ? s[0] - s[1] : s[1];
            c[2] = swap ? s[0] - 2 * s[1] + s[2] : s[2];
            const float g = std::clamp(f[7] + 0.5f, 0.02f, 0.98f);
            p.guess[size_t(py) * kPatch + px] = std::log(g / (1 - g));
        }
}

int main(int argc, char** argv) {
    if (argc < 5) Fail("see the top of train_smooth.cpp");
    std::vector<int> strides;
    for (char* next = argv[2]; *next;) {
        strides.push_back(int(strtol(next, &next, 10)));
        if (strides.back() < 1 || strides.back() > 16) Fail("strides go from 1 to 16");
        if (*next == ',') ++next;
        else if (*next) Fail("write the strides like 1,2,1");
    }
    const double minutes = atof(argv[3]);
    const int seed = atoi(argv[4]), depth = int(strides.size());
    if (depth < 2 || depth > 8) Fail("2 to 8 layers");

    size_t featureBytes = 0, targetBytes = 0;
    const auto* features = static_cast<const unsigned short*>(MapFile("all.features", featureBytes));
    const auto* targets = static_cast<const float*>(MapFile("all.targets", targetBytes));
    const size_t images = featureBytes / (size_t(H) * W * kSeen * 2);
    if (targetBytes != images * H * W * 3 * 4) Fail("all.features and all.targets don't belong together");

    std::mt19937 rng(seed);
    std::vector<Layer> net(depth);
    int margin = 0;
    for (int i = 0; i < depth; ++i) {
        Layer& l = net[i];
        l = {i ? kChannels : kSeen, i < depth - 1 ? kChannels : 1, strides[i]};
        margin += l.stride;
        l.w.assign(l.Taps() * 8, 0.f);
        l.b.assign(8, 0.f);
        std::normal_distribution<float> start(0, std::sqrt(2.f / float(l.Taps())) * (i == depth - 1 ? .05f : 1.f));
        for (size_t t = 0; t < l.Taps(); ++t)
            for (int o = 0; o < l.out; ++o) l.w[t * 8 + o] = start(rng);
    }
    if (H < kPatch + 2 * margin) Fail("the strides reach too far");
    if (argc > 5) {
        FILE* f = nullptr;
        bool ok = !fopen_s(&f, argv[5], "rb");
        for (Layer& l : net) {
            for (size_t t = 0; ok && t < l.Taps(); ++t) ok = fread(&l.w[t * 8], 4, l.out, f) == size_t(l.out);
            ok = ok && fread(l.b.data(), 4, l.out, f) == size_t(l.out);
        }
        if (!ok) Fail("can't read the starting weights");
        fclose(f);
    }

    // Look most often where the two frames differ: 10x10 cells at a time.
    constexpr int BH = H / 10, BW = W / 10;
    std::vector<double> chance;
    double total = 0;
    for (size_t i = 0; i < images; ++i)
        for (int y = 0; y < BH; ++y)
            for (int x = 0; x < BW; ++x) {
                double s = 0;
                for (int j = 0; j < 100; ++j) s += targets[((i * H + y * 10 + j / 10) * W + x * 10 + j % 10) * 3];
                chance.push_back(total += std::sqrt(s / 100) + .3);
            }

    const int threads = std::max(1, int(std::thread::hardware_concurrency()) - 2);
    std::vector<std::vector<Grad>> grads(threads, std::vector<Grad>(depth));
    std::vector<double> error(threads), before(threads);
    std::atomic<bool> stop{false};
    std::barrier go(threads + 1), done(threads + 1);

    auto work = [&](int id) {
        std::mt19937 r(seed * 1000 + id + 1);
        std::uniform_real_distribution<double> where(0, total);
        std::uniform_int_distribution<int> jitter(-20, 19);
        std::vector<Floats> x(depth), z(depth);
        Floats g, back;
        Patch patch;
        for (;;) {
            go.arrive_and_wait();
            if (stop) return;
            for (int i = 0; i < depth; ++i) {
                grads[id][i].w.assign(net[i].w.size(), 0.f);
                grads[id][i].b.assign(8, 0.f);
            }
            error[id] = before[id] = 0;
            for (int k = 0; k < kPerThread; ++k) {
                const size_t at = std::min(size_t(std::lower_bound(chance.begin(), chance.end(), where(r)) - chance.begin()),
                                           chance.size() - 1);
                const int block = int(at % (BH * BW));
                const int y0 = std::clamp(block / BW * 10 + jitter(r) - kPatch / 2, margin, H - kPatch - margin);
                const int x0 = std::clamp(block % BW * 10 + jitter(r) - kPatch / 2, margin, W - kPatch - margin);
                Cut(features, targets, at / (BH * BW), y0, x0, margin, int(r() & 7), patch);

                x[0] = patch.seen;
                int n = kPatch + 2 * margin;
                for (int i = 0; i < depth; ++i) {
                    Forward(net[i], x[i], n, z[i]);
                    n -= 2 * net[i].stride;
                    if (i == depth - 1) break;
                    x[i + 1].resize(z[i].size());
                    for (size_t c = 0; c < z[i].size(); ++c) x[i + 1][c] = z[i][c] > 0 ? z[i][c] : kLeak * z[i][c];
                }
                g.assign(size_t(kPatch) * kPatch * 8, 0.f);
                for (int c = 0; c < kPatch * kPatch; ++c) {
                    const float X = patch.cost[c * 3], Y = patch.cost[c * 3 + 1], Z = patch.cost[c * 3 + 2];
                    const float w = 1 / (1 + std::exp(-(z[depth - 1][size_t(c) * 8] + patch.guess[c])));
                    const float w0 = 1 / (1 + std::exp(-patch.guess[c]));
                    const float e = std::sqrt(std::max(w * w * X - 2 * w * Y + Z, 0.f) + 4);
                    error[id] += e;
                    before[id] += std::sqrt(std::max(w0 * w0 * X - 2 * w0 * Y + Z, 0.f) + 4);
                    g[size_t(c) * 8] = (w * X - Y) / e * w * (1 - w) / (kPatch * kPatch);
                }
                for (int i = depth - 1; i >= 0; --i) {
                    n += 2 * net[i].stride;
                    if (i < depth - 1)
                        for (size_t c = 0; c < g.size(); ++c)
                            if (z[i][c] <= 0) g[c] *= kLeak;
                    Backward(net[i], x[i], n, g, i ? &back : nullptr, grads[id][i]);
                    std::swap(g, back);
                }
            }
            done.arrive_and_wait();
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < threads; ++i) pool.emplace_back(work, i);

    // Adam, with a running average of the weights as the result.
    std::vector<Floats*> now;
    for (Layer& l : net) now.insert(now.end(), {&l.w, &l.b});
    std::vector<Floats> avg, m, v;
    for (Floats* a : now) {
        avg.push_back(*a);
        m.emplace_back(a->size(), 0.f);
        v.emplace_back(a->size(), 0.f);
    }
    const double rate = argc > 5 ? 1e-3 : 3e-3;
    const auto begin = std::chrono::steady_clock::now();
    double sum = 0, sumBefore = 0, reported = 0;
    int step = 0;
    for (;;) {
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        const double part = t / 60 / minutes;
        if (part >= 1) break;
        go.arrive_and_wait();
        done.arrive_and_wait();
        ++step;
        const float lr = float(rate * std::min(1.0, step / 100.0) * (.02 + .49 * (1 + std::cos(3.14159265 * part))));
        const float c1 = float(1 - std::pow(.9, step)), c2 = float(1 - std::pow(.999, step));
        for (size_t i = 0; i < now.size(); ++i)
            for (size_t c = 0; c < now[i]->size(); ++c) {
                float g = 0;
                for (int k = 0; k < threads; ++k) g += (i & 1 ? grads[k][i / 2].b : grads[k][i / 2].w)[c];
                g /= float(threads * kPerThread);
                m[i][c] = .9f * m[i][c] + .1f * g;
                v[i][c] = .999f * v[i][c] + .001f * g * g;
                (*now[i])[c] -= lr * (m[i][c] / c1) / (std::sqrt(v[i][c] / c2) + 1e-8f);
                avg[i][c] += (step > 300 ? .003f : 1.f) * ((*now[i])[c] - avg[i][c]);
            }
        for (int k = 0; k < threads; ++k) {
            sum += error[k];
            sumBefore += before[k];
        }
        if (t - reported > minutes * 60 / 8) {
            printf("%4.0f s  step %d  error %.4f of what it is without the network\n", t, step, sum / sumBefore);
            fflush(stdout);
            sum = sumBefore = 0;
            reported = t;
        }
    }
    stop = true;
    go.arrive_and_wait();
    for (auto& t : pool) t.join();

    FILE* f = nullptr;
    if (fopen_s(&f, argv[1], "wb")) Fail("can't write the result");
    for (int i = 0; i < depth; ++i) {
        for (size_t t = 0; t < net[i].Taps(); ++t) fwrite(&avg[i * 2][t * 8], 4, net[i].out, f);
        fwrite(avg[i * 2 + 1].data(), 4, net[i].out, f);
    }
    fclose(f);
    printf("%d steps\n", step);
    return 0;
}
