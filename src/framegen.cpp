#include "framegen.h"
#include <algorithm>
#include <iterator>

// Compiled from framegen.hlsl by build.bat.
#include "fx_CSLumaColor.h"
#include "fx_CSLuma.h"
#include "fx_CSDetail.h"
#include "fx_CSFlow.h"
#include "fx_CSFlowFine.h"
#include "fx_CSAgree.h"
#include "fx_CSAgreeFine.h"
#include "fx_CSMoving.h"
#include "fx_CSCover.h"
#include "fx_CSMedian.h"
#include "fx_CSMedianMid.h"
#include "fx_CSTrust.h"
#include "fx_CSPull.h"
#include "fx_CSPick.h"
#include "fx_CSGuess.h"
#include "fx_CSPlane.h"
#include "fx_CSGround.h"
#include "fx_CSCheck.h"
#include "fx_CSCut.h"
#include "fx_CSSplat.h"
#include "fx_CSResolve.h"
#include "fx_VSFull.h"
#include "fx_PSWarp.h"

// How far CSAgree looks, pass by pass, in grid cells. Always an even number of passes.
static const std::initializer_list<UINT> kCoarseStrides = {2, 1}, kFineStrides = {4, 1};

static constexpr UINT kPicksX = 64, kPicksY = 32, kGuesses = 128;  // same in framegen.hlsl

enum : UINT { kCoarsest = 1, kTemporal = 2, kTaps4 = 4, kWide = 8, kFastWarp = 16, kBack = 32 };  // F_* in framegen.hlsl

// ---------------------------------------------------------------- setup

bool FrameGen::Init(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
    Release();
    if (dev->GetFeatureLevel() < D3D_FEATURE_LEVEL_11_0) return false;
    dev_ = dev;
    ctx_ = ctx;
    bool ok = true;
    auto check = [&](HRESULT hr) { ok = ok && SUCCEEDED(hr); };
    auto cs = [&](const BYTE* code, size_t size, ComPtr<ID3D11ComputeShader>& out) {
        check(dev->CreateComputeShader(code, size, nullptr, &out));
    };
    cs(fx_CSLumaColor, sizeof(fx_CSLumaColor), lumaColor_);
    cs(fx_CSLuma, sizeof(fx_CSLuma), luma_);
    cs(fx_CSDetail, sizeof(fx_CSDetail), detail_);
    cs(fx_CSFlow, sizeof(fx_CSFlow), flow_);
    cs(fx_CSFlowFine, sizeof(fx_CSFlowFine), flowFine_);
    cs(fx_CSAgree, sizeof(fx_CSAgree), agree_);
    cs(fx_CSAgreeFine, sizeof(fx_CSAgreeFine), agreeFine_);
    cs(fx_CSMoving, sizeof(fx_CSMoving), moving_);
    cs(fx_CSCover, sizeof(fx_CSCover), makeCover_);
    cs(fx_CSMedian, sizeof(fx_CSMedian), median_);
    cs(fx_CSMedianMid, sizeof(fx_CSMedianMid), medianMid_);
    cs(fx_CSTrust, sizeof(fx_CSTrust), trust_);
    cs(fx_CSPull, sizeof(fx_CSPull), pull_);
    cs(fx_CSPick, sizeof(fx_CSPick), pick_);
    cs(fx_CSGuess, sizeof(fx_CSGuess), guess_);
    cs(fx_CSPlane, sizeof(fx_CSPlane), plane_);
    cs(fx_CSGround, sizeof(fx_CSGround), onGround_);
    cs(fx_CSCheck, sizeof(fx_CSCheck), check_);
    cs(fx_CSCut, sizeof(fx_CSCut), cut_);
    cs(fx_CSSplat, sizeof(fx_CSSplat), splat_);
    cs(fx_CSResolve, sizeof(fx_CSResolve), resolve_);
    check(dev->CreateVertexShader(fx_VSFull, sizeof(fx_VSFull), nullptr, &vs_));

    D3D11_SAMPLER_DESC samp{};
    samp.AddressU = samp.AddressV = samp.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    samp.MaxLOD = D3D11_FLOAT32_MAX;
    samp.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    check(dev->CreateSamplerState(&samp, &linear_));

    D3D11_BUFFER_DESC cb{};
    cb.ByteWidth = sizeof(Params);
    cb.Usage = D3D11_USAGE_DYNAMIC;
    cb.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cb.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    check(dev->CreateBuffer(&cb, nullptr, &params_));

    // Sizes as laid out in framegen.hlsl.
    ok = ok && MakeBuf(32, stats_) && MakeBuf(kPicksX * kPicksY * 20, picks_) &&
         MakeBuf(kGuesses * 40, guesses_) && MakeBuf(80, ground_);

    flowTimer_.Create(dev);
    warpTimer_.Create(dev);
    if (ok) check(dev->CreatePixelShader(fx_PSWarp, sizeof(fx_PSWarp), nullptr, &warp_));  // last: marks Ready()
    if (!ok) {
        Log(L"framegen: setup failed");
        Release();
    }
    return ok;
}

void FrameGen::Release() { *this = FrameGen(); }

bool FrameGen::MakeBuf(UINT bytes, Buf& out) {
    D3D11_BUFFER_DESC d{};
    d.ByteWidth = bytes;
    d.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
    d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
    D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
    ud.Format = DXGI_FORMAT_R32_TYPELESS;
    ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    ud.Buffer.NumElements = bytes / 4;
    ud.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
    D3D11_SHADER_RESOURCE_VIEW_DESC rd{};
    rd.Format = DXGI_FORMAT_R32_TYPELESS;
    rd.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
    rd.BufferEx.NumElements = bytes / 4;
    rd.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
    return SUCCEEDED(dev_->CreateBuffer(&d, nullptr, &out.buf)) &&
           SUCCEEDED(dev_->CreateUnorderedAccessView(out.buf.Get(), &ud, &out.uav)) &&
           SUCCEEDED(dev_->CreateShaderResourceView(out.buf.Get(), &rd, &out.srv));
}

bool FrameGen::MakeTex(UINT w, UINT h, DXGI_FORMAT fmt, Tex& out) {
    out = Tex();
    D3D11_TEXTURE2D_DESC d{};
    d.Width = out.w = w;
    d.Height = out.h = h;
    d.MipLevels = d.ArraySize = d.SampleDesc.Count = 1;
    d.Format = fmt;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    return SUCCEEDED(dev_->CreateTexture2D(&d, nullptr, &out.tex)) &&
           SUCCEEDED(dev_->CreateShaderResourceView(out.tex.Get(), nullptr, &out.srv)) &&
           SUCCEEDED(dev_->CreateUnorderedAccessView(out.tex.Get(), nullptr, &out.uav));
}

bool FrameGen::EnsureTextures(const D3D11_TEXTURE2D_DESC& src) {
    if (src.Width == w_ && src.Height == h_ && src.Format == fmt_ && fast_ == builtFast_) return true;
    w_ = h_ = 0;
    frames_ = 0;

    D3D11_TEXTURE2D_DESC d = src;
    d.Usage = D3D11_USAGE_DEFAULT;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    d.CPUAccessFlags = d.MiscFlags = 0;
    auto color = [&](ComPtr<ID3D11Texture2D>& tex, ComPtr<ID3D11ShaderResourceView>& srv) {
        return SUCCEEDED(dev_->CreateTexture2D(&d, nullptr, tex.ReleaseAndGetAddressOf())) &&
               SUCCEEDED(dev_->CreateShaderResourceView(tex.Get(), nullptr, srv.ReleaseAndGetAddressOf()));
    };
    bool ok = color(color_[0], colorSrv_[0]) && color(color_[1], colorSrv_[1]) && color(out_, outSrv_) &&
              SUCCEEDED(dev_->CreateRenderTargetView(out_.Get(), nullptr, outRtv_.ReleaseAndGetAddressOf()));

    // Motion is searched at about 540 lines (half that on slow GPUs) whatever the
    // picture size, down to a level just a few texels tall that catches big moves.
    const DXGI_FORMAT vec = DXGI_FORMAT_R16G16B16A16_FLOAT;
    base_ = std::max(2.0f, src.Height / 540.0f);
    if (fast_ && src.Height > 600) base_ *= 2;
    UINT w = UINT(src.Width / base_ + 0.01f), h = UINT(src.Height / base_ + 0.01f);
    for (levels_ = 0; ok && levels_ < kMaxLevels; w = (w + 1) / 2, h = (h + 1) / 2) {
        ok = MakeTex(w, h, DXGI_FORMAT_R16_FLOAT, movingTex_[levels_]) &&
             MakeTex(w, h, DXGI_FORMAT_R16_FLOAT, lumaTex_[levels_]);
        for (int i = 0; i < 2; ++i) ok = ok && MakeTex(w, h, DXGI_FORMAT_R16G16_FLOAT, pyramid_[i][levels_]);
        for (int i = 0; i < 2 && levels_ > 0; ++i)
            ok = ok && MakeTex(w, h, vec, level_[i][levels_]) && MakeTex(w, h, vec, temp_[i][levels_]);
        ++levels_;
        if (std::min(w, h) <= 20) break;
    }
    ok = ok && levels_ >= 2;
    for (Tex& t : overlay_) ok = ok && MakeTex(pyramid_[0][0].w, pyramid_[0][0].h, DXGI_FORMAT_R8G8B8A8_UNORM, t);
    ok = ok && MakeTex(pyramid_[0][0].w, pyramid_[0][0].h, DXGI_FORMAT_R8G8B8A8_UNORM, cover_);
    if (ok) {
        const UINT gw = pyramid_[0][1].w, gh = pyramid_[0][1].h;
        for (int i = 0; i < 2; ++i)
            ok = ok && MakeTex(gw, gh, vec, raw_[i]) && MakeTex(gw, gh, vec, flowTex_[i]) &&
                 MakeTex(gw, gh, DXGI_FORMAT_R32_UINT, splats_[i]);
        ok = ok && MakeTex(gw, gh, vec, mid_) && MakeTex(gw, gh, vec, midRaw_);
    }
    if (!ok) {
        Log(L"framegen: couldn't create textures for %ux%u", src.Width, src.Height);
        return false;
    }
    w_ = src.Width;
    h_ = src.Height;
    fmt_ = src.Format;
    builtFast_ = fast_;
    Log(L"framegen: %ux%u, motion grid %ux%u%s", w_, h_, mid_.w, mid_.h, fast_ ? L" (fast)" : L"");
    return true;
}

// ---------------------------------------------------------------- work

void FrameGen::Dispatch(ID3D11ComputeShader* cs, Params p, const Tex& grid,
                        std::initializer_list<ID3D11ShaderResourceView*> in,
                        std::initializer_list<ID3D11UnorderedAccessView*> out, UINT groupsX, UINT groupsY) {
    p.videoSize[0] = float(w_);
    p.videoSize[1] = float(h_);
    p.gridSize[0] = float(grid.w);
    p.gridSize[1] = float(grid.h);
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx_->Map(params_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) return;
    memcpy(m.pData, &p, sizeof(p));
    ctx_->Unmap(params_.Get(), 0);

    ID3D11ShaderResourceView* noSrv[kMaxInputs] = {};
    ID3D11UnorderedAccessView* noUav[3] = {};
    ctx_->CSSetShader(cs, nullptr, 0);
    ctx_->CSSetConstantBuffers(0, 1, params_.GetAddressOf());
    ctx_->CSSetSamplers(0, 1, linear_.GetAddressOf());
    ctx_->CSSetUnorderedAccessViews(0, UINT(out.size()), out.begin(), nullptr);
    ctx_->CSSetShaderResources(0, UINT(in.size()), in.begin());
    if (groupsX) ctx_->Dispatch(groupsX, groupsY, 1);
    else ctx_->Dispatch((grid.w + 7) / 8, (grid.h + 7) / 8, 1);
    ctx_->CSSetShaderResources(0, kMaxInputs, noSrv);
    ctx_->CSSetUnorderedAccessViews(0, 3, noUav, nullptr);
}

// Coarse to fine: each level starts from the one above and corrects it. Both
// directions go side by side so the GPU can overlap them.
void FrameGen::EstimateFlow(int prev, int next) {
    const int src[2] = {prev, next}, dst[2] = {next, prev};
    // Holds until the pyramids are next rebuilt; the same for both directions.
    const Tex* moving = movingTex_;
    Params m{};
    m.flags = hasPrevFlow_ ? kTemporal : 0;
    const Tex& before = overlay_[overlayNow_];
    overlayNow_ ^= 1;
    Dispatch(moving_.Get(), m, moving[0],
             {pyramid_[prev][0].srv.Get(), pyramid_[next][0].srv.Get(), before.srv.Get(), nullptr,
              moving[std::min(5, levels_ - 1)].srv.Get()},
             {moving[0].uav.Get(), overlay_[overlayNow_].uav.Get()});
    Dispatch(makeCover_.Get(), m, cover_, {nullptr, nullptr, overlay_[overlayNow_].srv.Get()},
             {nullptr, cover_.uav.Get()});
    for (int l = 1; l < levels_; ++l)
        Dispatch(luma_.Get(), Params{}, moving[l], {moving[l - 1].srv.Get()}, {moving[l].uav.Get()});
    for (int l = levels_ - 1; l >= 1; --l) {
        const Tex& grid = pyramid_[0][l];
        const bool top = l == levels_ - 1;
        Params p{};
        p.lumaSize[0] = float(grid.w);
        p.lumaSize[1] = float(grid.h);
        p.cell = p.texel = base_ * float(1 << l);
        p.flags = (top ? kCoarsest : 0) | (hasPrevFlow_ ? kTemporal : 0) | (l == 2 || l == 3 ? kWide : 0);
        for (int d = 0; d < 2; ++d)
            Dispatch(flow_.Get(), p, grid,
                     {pyramid_[src[d]][l].srv.Get(), pyramid_[dst[d]][l].srv.Get(),
                      top ? nullptr : level_[d][l + 1].srv.Get(), flowTex_[d].srv.Get(), moving[l].srv.Get()},
                     {temp_[d][l].uav.Get()});
        for (int d = 0; d < 2; ++d)
            Dispatch(median_.Get(), p, grid, {nullptr, nullptr, temp_[d][l].srv.Get()}, {level_[d][l].uav.Get()});
        Agree(agree_.Get(), p, grid, l, level_[0][l], level_[1][l], prev, next, kCoarseStrides);
    }
    Params p{};
    p.lumaSize[0] = float(pyramid_[0][0].w);
    p.lumaSize[1] = float(pyramid_[0][0].h);
    p.cell = base_ * 2;
    p.texel = base_;
    for (int d = 0; d < 2; ++d)
        Dispatch(flowFine_.Get(), p, mid_,
                 {pyramid_[src[d]][0].srv.Get(), pyramid_[dst[d]][0].srv.Get(), level_[d][1].srv.Get(), nullptr,
                  moving[0].srv.Get()},
                 {temp_[d][1].uav.Get()});
    for (int d = 0; d < 2; ++d)
        Dispatch(median_.Get(), p, mid_, {nullptr, nullptr, temp_[d][1].srv.Get()}, {raw_[d].uav.Get()});
    Agree(agreeFine_.Get(), p, mid_, 0, raw_[0], raw_[1], prev, next, kFineStrides);
}

// Passes of CSAgree on both directions, in place.
void FrameGen::Agree(ID3D11ComputeShader* cs, Params p, const Tex& grid, int level, const Tex& ab, const Tex& ba,
                     int prev, int next, std::initializer_list<UINT> strides) {
    const Tex* flow[2] = {&ab, &ba};
    const int src[2] = {prev, next}, dst[2] = {next, prev}, scratch = std::max(level, 1);
    int i = 0;
    for (UINT stride : strides) {  // an even number, so the result ends up where it was
        p.stride = stride;
        for (int d = 0; d < 2; ++d) {
            const Tex &from = i & 1 ? temp_[d][scratch] : *flow[d], &to = i & 1 ? *flow[d] : temp_[d][scratch];
            Dispatch(cs, p, grid,
                     {pyramid_[src[d]][level].srv.Get(), pyramid_[dst[d]][level].srv.Get(), from.srv.Get(), nullptr,
                      movingTex_[level].srv.Get()},
                     {to.uav.Get()});
        }
        ++i;
    }
}

void FrameGen::SetFast(bool fast) {
    if (fast == fast_) return;
    fast_ = fast;
    flowTimer_.ms = warpTimer_.ms = 0;  // measure the new setting from scratch
}

bool FrameGen::Push(ID3D11Texture2D* frame, bool estimate) {
    D3D11_TEXTURE2D_DESC d{};
    frame->GetDesc(&d);
    if (!Ready() || !EnsureTextures(d)) return false;
    if (!frames_) hasPrevFlow_ = false;
    flowTimer_.Begin(ctx_.Get());
    cur_ ^= 1;
    frames_ = std::min(frames_ + 1, 2);
    ctx_->OMSetRenderTargets(0, nullptr, nullptr);
    ctx_->CopyResource(color_[cur_].Get(), frame);

    for (int l = 0; l < levels_; ++l) {
        Params p{};
        p.flags = (l == 0 && base_ > 2) ? kTaps4 : 0;
        Dispatch(l == 0 ? lumaColor_.Get() : luma_.Get(), p, lumaTex_[l],
                 {l == 0 ? colorSrv_[cur_].Get() : lumaTex_[l - 1].srv.Get()}, {lumaTex_[l].uav.Get()});
        Dispatch(detail_.Get(), p, lumaTex_[l], {lumaTex_[l].srv.Get()}, {pyramid_[cur_][l].uav.Get()});
    }
    if (frames_ == 2 && estimate) {
        const int prev = cur_ ^ 1;
        EstimateFlow(prev, cur_);
        Params p{};
        p.cell = base_ * 2;
        p.texel = base_;
        p.lumaSize[0] = float(pyramid_[0][0].w);
        p.lumaSize[1] = float(pyramid_[0][0].h);
        for (int d = 0; d < 2; ++d) {
            const Tex* trusted = temp_[d];  // [1] is grid size
            const int top = std::min(levels_ - 1, 6);
            Dispatch(trust_.Get(), p, mid_, {nullptr, nullptr, raw_[d].srv.Get(), raw_[d ^ 1].srv.Get()},
                     {trusted[1].uav.Get()});
            for (int l = 2; l <= top; ++l)
                Dispatch(pull_.Get(), p, trusted[l], {nullptr, nullptr, trusted[l - 1].srv.Get()}, {trusted[l].uav.Get()});
            if (d == 0) {
                Dispatch(pick_.Get(), p, mid_, {nullptr, nullptr, trusted[1].srv.Get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                          nullptr, nullptr, nullptr, overlay_[overlayNow_].srv.Get()},
                         {picks_.uav.Get()}, kPicksX / 8, kPicksY / 8);
                Dispatch(guess_.Get(), p, mid_,
                         {picks_.srv.Get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                          ground_.srv.Get()},
                         {guesses_.uav.Get()}, kGuesses / 64);
                Dispatch(plane_.Get(), p, mid_, {picks_.srv.Get(), guesses_.srv.Get()}, {ground_.uav.Get()}, 1);
            }
            p.flags = d ? kBack : 0;
            auto level = [&](int l) { return trusted[std::min(l, top)].srv.Get(); };
            const Tex* area = level_[0];  // the search is done with it
            Dispatch(onGround_.Get(), p, mid_,
                     {pyramid_[d ? cur_ : prev][0].srv.Get(), pyramid_[d ? prev : cur_][0].srv.Get(), raw_[d].srv.Get(),
                      nullptr, movingTex_[0].srv.Get(), nullptr, nullptr, nullptr, nullptr, nullptr, ground_.srv.Get(), nullptr,
                      nullptr, overlay_[overlayNow_].srv.Get()},
                     {area[1].uav.Get()});
            for (int l = 2; l <= top; ++l)
                Dispatch(pull_.Get(), p, area[l], {nullptr, nullptr, area[l - 1].srv.Get()}, {area[l].uav.Get()});
            Dispatch(check_.Get(), p, mid_,
                     {pyramid_[d ? cur_ : prev][0].srv.Get(), pyramid_[d ? prev : cur_][0].srv.Get(), raw_[d].srv.Get(),
                      raw_[d ^ 1].srv.Get(), movingTex_[0].srv.Get(), level(1), level(2), level(3), level(4), level(5), ground_.srv.Get(),
                      area[std::min(4, top)].srv.Get(), area[std::min(6, top)].srv.Get(), overlay_[overlayNow_].srv.Get()},
                     {area[1].uav.Get()});
            // Specks left over from all those decisions.
            Dispatch(median_.Get(), p, mid_, {nullptr, nullptr, area[1].srv.Get()}, {trusted[1].uav.Get()});
            Dispatch(median_.Get(), p, mid_, {nullptr, nullptr, trusted[1].srv.Get()}, {flowTex_[d].uav.Get()});
        }
        const UINT zero[4] = {};
        ctx_->ClearUnorderedAccessViewUint(stats_.uav.Get(), zero);
        Dispatch(cut_.Get(), p, mid_, {nullptr, nullptr, flowTex_[0].srv.Get(), nullptr, movingTex_[0].srv.Get()},
                 {stats_.uav.Get()});
        hasPrevFlow_ = true;
    }
    flowTimer_.End(ctx_.Get());
    return true;
}

ID3D11ShaderResourceView* FrameGen::Render(float phase) {
    const int prev = cur_ ^ 1;
    if (frames_ < 2 || phase >= 0.999f) return colorSrv_[cur_].Get();
    if (phase <= 0.001f) return colorSrv_[prev].Get();
    warpTimer_.Begin(ctx_.Get());

    const UINT zero[4] = {};
    for (Tex& s : splats_) ctx_->ClearUnorderedAccessViewUint(s.uav.Get(), zero);
    Params p{};
    p.cell = base_ * 2;
    p.phase = phase;
    p.lumaSize[0] = float(pyramid_[0][0].w);
    p.lumaSize[1] = float(pyramid_[0][0].h);
    p.flags = fast_ ? kFastWarp : 0;
    Dispatch(splat_.Get(), p, mid_, {nullptr, nullptr, flowTex_[0].srv.Get(), flowTex_[1].srv.Get()},
             {nullptr, splats_[0].uav.Get(), splats_[1].uav.Get()});
    Dispatch(resolve_.Get(), p, mid_,
             {pyramid_[prev][0].srv.Get(), pyramid_[cur_][0].srv.Get(), flowTex_[0].srv.Get(), flowTex_[1].srv.Get(),
              splats_[0].srv.Get(), splats_[1].srv.Get(), nullptr, nullptr, nullptr, nullptr, ground_.srv.Get(), nullptr,
              nullptr, overlay_[overlayNow_].srv.Get()},
             {midRaw_.uav.Get()});
    Dispatch(medianMid_.Get(), p, mid_, {nullptr, nullptr, midRaw_.srv.Get()}, {mid_.uav.Get()});

    // params_ still holds this phase and grid from the last pass.
    ID3D11ShaderResourceView* in[5] = {colorSrv_[prev].Get(), colorSrv_[cur_].Get(), mid_.srv.Get(), stats_.srv.Get(),
                                       cover_.srv.Get()};
    ID3D11ShaderResourceView* none[5] = {};
    const D3D11_VIEWPORT vp = {0, 0, float(w_), float(h_), 0, 1};
    ctx_->OMSetRenderTargets(1, outRtv_.GetAddressOf(), nullptr);
    ctx_->OMSetBlendState(nullptr, nullptr, 0xffffffff);
    ctx_->RSSetState(nullptr);
    ctx_->RSSetViewports(1, &vp);
    ctx_->IASetInputLayout(nullptr);
    ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx_->VSSetShader(vs_.Get(), nullptr, 0);
    ctx_->PSSetShader(warp_.Get(), nullptr, 0);
    ctx_->PSSetConstantBuffers(0, 1, params_.GetAddressOf());
    ctx_->PSSetSamplers(0, 1, linear_.GetAddressOf());
    ctx_->PSSetShaderResources(0, 5, in);
    ctx_->Draw(3, 0);
    ctx_->PSSetShaderResources(0, 5, none);
    ctx_->OMSetRenderTargets(0, nullptr, nullptr);
    warpTimer_.End(ctx_.Get());
    return outSrv_.Get();
}
