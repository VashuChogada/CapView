// Runs CapView's own shaders on raw video, for training and testing the two
// small networks. Built and called by tool.py; pictures go in on stdin and
// come out on stdout, 4 bytes per pixel, blue first.
//
//   modeltool scale  <gpu|warp> <w> <h>          every picture at twice its size
//   modeltool smooth <gpu|warp> <w> <h> <skip>   the picture halfway between each two frames
//   modeltool gather <gpu|warp> <every> <features> <targets>
//                    1080p video in which every other frame is hidden from the
//                    app; writes what the smooth motion network sees and what
//                    the best answer would have been
//   modeltool time   <w> <h>                     GPU milliseconds, given two frames
//
// warp is Windows' software graphics: slow, but needs no graphics card.
#include "common.h"  // first: it sets up windows.h
#include <d3d11.h>
#include <fcntl.h>
#include <io.h>
#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>
#include "gputimer.h"
#define private public  // for the textures between the passes
#include "framegen.h"
#undef private
#include "neural.h"

using Bytes = std::vector<BYTE>;

void Log(const wchar_t* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vfwprintf(stderr, fmt, args);
    va_end(args);
    fputwc(L'\n', stderr);
}

static ComPtr<ID3D11Device> g_dev;
static ComPtr<ID3D11DeviceContext> g_ctx;

static void Fail(const char* what) {
    fprintf(stderr, "modeltool: %s\n", what);
    exit(1);
}

static bool ReadFrame(Bytes& frame) { return fread(frame.data(), 1, frame.size(), stdin) == frame.size(); }

static ComPtr<ID3D11Texture2D> FrameTexture(UINT w, UINT h) {
    const D3D11_TEXTURE2D_DESC d{w, h, 1, 1, DXGI_FORMAT_B8G8R8A8_UNORM, {1, 0}, D3D11_USAGE_DEFAULT,
                                 D3D11_BIND_SHADER_RESOURCE, 0, 0};
    ComPtr<ID3D11Texture2D> tex;
    if (FAILED(g_dev->CreateTexture2D(&d, nullptr, &tex))) Fail("out of video memory");
    return tex;
}

// Copies a texture back from the GPU, without padding between the rows.
static Bytes ReadBack(ID3D11Texture2D* tex, UINT pixelBytes) {
    D3D11_TEXTURE2D_DESC d;
    tex->GetDesc(&d);
    d.Usage = D3D11_USAGE_STAGING;
    d.BindFlags = d.MiscFlags = 0;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    static ComPtr<ID3D11Texture2D> staging;
    D3D11_TEXTURE2D_DESC have{};
    if (staging) staging->GetDesc(&have);
    if (have.Width != d.Width || have.Height != d.Height || have.Format != d.Format)
        if (FAILED(g_dev->CreateTexture2D(&d, nullptr, staging.ReleaseAndGetAddressOf()))) Fail("out of memory");
    g_ctx->CopyResource(staging.Get(), tex);
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(g_ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m))) Fail("can't read the picture back");
    const size_t row = size_t(d.Width) * pixelBytes;
    Bytes out(row * d.Height);
    for (UINT y = 0; y < d.Height; ++y) memcpy(&out[y * row], static_cast<BYTE*>(m.pData) + size_t(y) * m.RowPitch, row);
    g_ctx->Unmap(staging.Get(), 0);
    return out;
}

static void StartFrameGen(FrameGen& gen) {
    if (!gen.Init(g_dev.Get(), g_ctx.Get())) Fail("smooth motion can't start");
    gen.menuFor_ = 1 << 30;  // always look for menus, so every run gives the same
}

static void Scale(UINT w, UINT h) {
    NeuralScaler net;
    if (!net.Init(g_dev.Get(), g_ctx.Get())) Fail("AI scaling can't start");
    auto tex = FrameTexture(w, h);
    ComPtr<ID3D11ShaderResourceView> srv;
    g_dev->CreateShaderResourceView(tex.Get(), nullptr, &srv);
    Bytes frame(size_t(w) * h * 4);
    while (ReadFrame(frame)) {
        g_ctx->UpdateSubresource(tex.Get(), 0, nullptr, frame.data(), w * 4, 0);
        ID3D11Texture2D* result = net.Run(srv.Get(), w, h);
        if (!result) Fail("out of video memory");
        Bytes out = ReadBack(result, 4);
        for (size_t i = 0; i < out.size(); i += 4) std::swap(out[i], out[i + 2]);
        fwrite(out.data(), 1, out.size(), stdout);
    }
}

static void Smooth(UINT w, UINT h, int skip) {
    FrameGen gen;
    StartFrameGen(gen);
    auto tex = FrameTexture(w, h);
    Bytes frame(size_t(w) * h * 4);
    for (int n = 0; ReadFrame(frame); ++n) {
        g_ctx->UpdateSubresource(tex.Get(), 0, nullptr, frame.data(), w * 4, 0);
        if (!gen.Push(tex.Get())) Fail("out of video memory");
        if (n == 0 || n - 1 < skip) continue;
        ComPtr<ID3D11Resource> res;
        ComPtr<ID3D11Texture2D> made;
        gen.Render(0.5f)->GetResource(&res);
        res.As(&made);
        const Bytes out = ReadBack(made.Get(), 4);
        fwrite(out.data(), 1, out.size(), stdout);
    }
}

// Averages 2x2 pixels, blue green red.
static std::vector<float> Half(const Bytes& s, int w, int h) {
    std::vector<float> d(size_t(w / 2) * (h / 2) * 3);
    for (int y = 0; y < h / 2; ++y)
        for (int x = 0; x < w / 2; ++x)
            for (int c = 0; c < 3; ++c) {
                const BYTE* p = &s[(size_t(y) * 2 * w + x * 2) * 4 + c];
                d[(size_t(y) * (w / 2) + x) * 3 + c] = (p[0] + p[4] + p[w * 4] + p[w * 4 + 4]) / 4.0f;
            }
    return d;
}

static void Gather(int every, const char* featureFile, const char* targetFile) {
    const int W = 1920, H = 1080, CW = W / 4, CH = H / 4;
    FrameGen gen;
    StartFrameGen(gen);
    auto tex = FrameTexture(W, H);
    FILE *features = nullptr, *targets = nullptr;
    if (fopen_s(&features, featureFile, "wb") || fopen_s(&targets, targetFile, "wb")) Fail("can't write the samples");
    Bytes frame(size_t(W) * H * 4), hidden(frame.size());
    int made = 0, count = 0;
    for (int n = 0; ReadFrame(n & 1 ? hidden : frame); ++n) {
        if (n & 1) continue;
        g_ctx->UpdateSubresource(tex.Get(), 0, nullptr, frame.data(), W * 4, 0);
        if (!gen.Push(tex.Get())) Fail("out of video memory");
        if (n < 8 || ++made % every) continue;
        if (gen.Render(0.5f) != gen.outSrv_.Get()) continue;  // it showed a real frame

        Bytes look[4];
        for (int i = 0; i < 4; ++i) look[i] = ReadBack(gen.look_[i].tex.Get(), 8);
        const size_t cells = size_t(CW) * CH;
        if (look[0].size() != cells * 8) Fail("unexpected size, did the shader change?");
        std::vector<UINT64> seen(cells * 4);
        for (size_t c = 0; c < cells; ++c)
            for (int i = 0; i < 4; ++i) memcpy(&seen[c * 4 + i], &look[i][c * 8], 8);
        fwrite(seen.data(), 8, seen.size(), features);

        // Error of leaning w towards B: w^2 * dd - 2w * de + ee, per 4x4 pixels.
        const auto a = Half(ReadBack(gen.pair_[0].Get(), 4), W, H), b = Half(ReadBack(gen.pair_[1].Get(), 4), W, H),
                   t = Half(hidden, W, H);
        std::vector<float> best(cells * 3);
        for (int y = 0; y < H / 2; ++y)
            for (int x = 0; x < W / 2; ++x) {
                float* s = &best[(size_t(y / 2) * CW + x / 2) * 3];
                for (int c = 0; c < 3; ++c) {
                    const size_t i = (size_t(y) * (W / 2) + x) * 3 + c;
                    const float d = b[i] - a[i], e = t[i] - a[i];
                    s[0] += d * d / 12;
                    s[1] += d * e / 12;
                    s[2] += e * e / 12;
                }
            }
        fwrite(best.data(), 4, best.size(), targets);
        ++count;
    }
    fclose(features);
    fclose(targets);
    printf("%d\n", count);
}

static void Time(UINT w, UINT h) {
    Bytes frame(size_t(w) * h * 4);
    ComPtr<ID3D11Texture2D> tex[2];
    for (auto& t : tex) {
        if (!ReadFrame(frame)) Fail("needs two frames");
        t = FrameTexture(w, h);
        g_ctx->UpdateSubresource(t.Get(), 0, nullptr, frame.data(), w * 4, 0);
    }
    ComPtr<ID3D11ShaderResourceView> srv;
    g_dev->CreateShaderResourceView(tex[0].Get(), nullptr, &srv);
    const D3D11_QUERY_DESC qd{D3D11_QUERY_EVENT, 0};
    ComPtr<ID3D11Query> query;
    g_dev->CreateQuery(&qd, &query);
    auto wait = [&] {
        g_ctx->End(query.Get());
        BOOL done;
        while (g_ctx->GetData(query.Get(), &done, sizeof(done), 0) != S_OK) {}
    };
    auto best = [&](int runs, const std::function<void()>& work) {  // fastest of several tries
        double ms = 1e9;
        LARGE_INTEGER f, a, b;
        QueryPerformanceFrequency(&f);
        for (int k = 0; k < 8; ++k) {
            wait();
            QueryPerformanceCounter(&a);
            for (int i = 0; i < runs; ++i) work();
            wait();
            QueryPerformanceCounter(&b);
            ms = std::min(ms, (b.QuadPart - a.QuadPart) * 1000.0 / f.QuadPart / runs);
        }
        return ms;
    };
    NeuralScaler net;
    FrameGen gen;
    if (!net.Init(g_dev.Get(), g_ctx.Get())) Fail("AI scaling can't start");
    StartFrameGen(gen);
    for (auto& t : tex) gen.Push(t.Get());
    printf("%.3f ", best(40, [&] { net.Run(srv.Get(), w, h); }));
    printf("%.3f\n", best(60, [&] { gen.Render(0.5f); }));
}

int main(int argc, char** argv) {
    const std::string job = argc > 1 ? argv[1] : "";
    auto num = [&](int i) { return i < argc ? atoi(argv[i]) : 0; };
    const bool timing = job == "time", warp = !timing && argc > 2 && !strcmp(argv[2], "warp");
    _setmode(_fileno(stdin), _O_BINARY);
    if (job == "scale" || job == "smooth") _setmode(_fileno(stdout), _O_BINARY);
    if (!timing) SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);

    const D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
    if (FAILED(D3D11CreateDevice(nullptr, warp ? D3D_DRIVER_TYPE_WARP : D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, &level, 1,
                                 D3D11_SDK_VERSION, &g_dev, nullptr, &g_ctx)))
        Fail("no DirectX 11 graphics card; try --device warp");
    if (job == "scale" && argc == 5) Scale(num(3), num(4));
    else if (job == "smooth" && argc == 6) Smooth(num(3), num(4), num(5));
    else if (job == "gather" && argc == 6) Gather(std::max(1, num(3)), argv[4], argv[5]);
    else if (timing && argc == 4) Time(num(2), num(3));
    else Fail("see the top of modeltool.cpp for how to call this");
    return 0;
}
