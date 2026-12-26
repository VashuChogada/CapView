#pragma once
#include "common.h"
#include <d3d11.h>
#include <iterator>

// GPU time of one block of work, read back a few frames later without stalling.
struct GpuTimer {
    struct Slot {
        ComPtr<ID3D11Query> disjoint, begin, end;
        bool pending = false;
    } slots[6];
    int index = 0;
    bool open = false;
    float ms = 0;  // smoothed
    void Create(ID3D11Device* dev);
    void Begin(ID3D11DeviceContext* ctx);
    void End(ID3D11DeviceContext* ctx);
};

inline void GpuTimer::Create(ID3D11Device* dev) {
    const D3D11_QUERY_DESC disjoint{D3D11_QUERY_TIMESTAMP_DISJOINT, 0}, stamp{D3D11_QUERY_TIMESTAMP, 0};
    for (Slot& s : slots) {
        dev->CreateQuery(&disjoint, &s.disjoint);
        dev->CreateQuery(&stamp, &s.begin);
        dev->CreateQuery(&stamp, &s.end);
    }
}

inline void GpuTimer::Begin(ID3D11DeviceContext* ctx) {
    Slot& s = slots[index];
    open = false;
    if (!s.disjoint || !s.begin || !s.end) return;
    if (s.pending) {
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
        UINT64 a = 0, b = 0;
        const UINT flag = D3D11_ASYNC_GETDATA_DONOTFLUSH;
        if (ctx->GetData(s.disjoint.Get(), &dj, sizeof(dj), flag) != S_OK ||
            ctx->GetData(s.begin.Get(), &a, sizeof(a), flag) != S_OK ||
            ctx->GetData(s.end.Get(), &b, sizeof(b), flag) != S_OK)
            return;  // the GPU is behind: skip this measurement
        s.pending = false;
        if (!dj.Disjoint && dj.Frequency && b > a) {
            const float v = float(double(b - a) * 1000.0 / double(dj.Frequency));
            ms = ms > 0 ? ms + (v - ms) * 0.1f : v;
        }
    }
    ctx->Begin(s.disjoint.Get());
    ctx->End(s.begin.Get());
    open = true;
}

inline void GpuTimer::End(ID3D11DeviceContext* ctx) {
    if (!open) return;
    Slot& s = slots[index];
    ctx->End(s.end.Get());
    ctx->End(s.disjoint.Get());
    s.pending = true;
    open = false;
    index = (index + 1) % int(std::size(slots));
}
