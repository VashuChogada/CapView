#include "framegen.h"
#include <algorithm>
#include <iterator>
#include "framegen_weights.h"

// Compiled from framegen.hlsl by build.bat.
#include "fx_CSLumaColor.h"
#include "fx_CSLuma.h"
#include "fx_CSDetail.h"
#include "fx_CSTint.h"
#include "fx_CSFlow.h"
#include "fx_CSFlowFine.h"
#include "fx_CSAgree.h"
#include "fx_CSAgreeFine.h"
#include "fx_CSMoving.h"
#include "fx_CSBroken.h"
#include "fx_CSSettle.h"
#include "fx_CSCover.h"
#include "fx_CSMedian.h"
#include "fx_CSMedianMid.h"
#include "fx_CSTrust.h"
#include "fx_CSPull.h"
#include "fx_CSPick.h"
#include "fx_CSGuess.h"
#include "fx_CSPlane.h"
#include "fx_CSGround.h"
#include "fx_CSCount.h"
#include "fx_CSMenu.h"
#include "fx_CSBlocks.h"
#include "fx_CSLines.h"
#include "fx_CSLayers.h"
#include "fx_CSWindow.h"
#include "fx_CSBars.h"
#include "fx_CSChoose.h"
#include "fx_CSSmooth.h"
#include "fx_CSCheck.h"
#include "fx_CSCut.h"
#include "fx_CSSplat.h"
#include "fx_CSResolve.h"
#include "fx_VSFull.h"
#include "fx_PSWarp.h"
#include "fx_CSLook.h"
#include "fx_CSLeanFirst.h"
#include "fx_CSLean.h"
#include "fx_CSLeanLast.h"
#include "fx_PSBlend.h"

// How far CSAgree looks, pass by pass, in grid cells. Always an even number of passes.
static const std::initializer_list<UINT> kCoarseStrides = {2, 1}, kFineStrides = {4, 1};

static constexpr UINT kPicksX = 64, kPicksY = 32, kGuesses = 128;  // same in framegen.hlsl

enum : UINT { kCoarsest = 1, kTemporal = 2, kTaps4 = 4, kWide = 8, kFastWarp = 16, kBack = 32, kMenu = 64 };  // F_* in framegen.hlsl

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
    cs(fx_CSTint, sizeof(fx_CSTint), makeTint_);
    cs(fx_CSFlow, sizeof(fx_CSFlow), flow_);
    cs(fx_CSFlowFine, sizeof(fx_CSFlowFine), flowFine_);
    cs(fx_CSAgree, sizeof(fx_CSAgree), agree_);
    cs(fx_CSAgreeFine, sizeof(fx_CSAgreeFine), agreeFine_);
    cs(fx_CSMoving, sizeof(fx_CSMoving), moving_);
    cs(fx_CSBroken, sizeof(fx_CSBroken), findBroken_);
    cs(fx_CSSettle, sizeof(fx_CSSettle), settle_);
    cs(fx_CSCover, sizeof(fx_CSCover), makeCover_);
    cs(fx_CSMedian, sizeof(fx_CSMedian), median_);
    cs(fx_CSMedianMid, sizeof(fx_CSMedianMid), medianMid_);
    cs(fx_CSTrust, sizeof(fx_CSTrust), trust_);
    cs(fx_CSPull, sizeof(fx_CSPull), pull_);
    cs(fx_CSPick, sizeof(fx_CSPick), pick_);
    cs(fx_CSGuess, sizeof(fx_CSGuess), guess_);
    cs(fx_CSPlane, sizeof(fx_CSPlane), plane_);
    cs(fx_CSGround, sizeof(fx_CSGround), onGround_);
    cs(fx_CSCount, sizeof(fx_CSCount), count_);
    cs(fx_CSMenu, sizeof(fx_CSMenu), findMenu_);
    cs(fx_CSBlocks, sizeof(fx_CSBlocks), makeBlocks_);
    cs(fx_CSLines, sizeof(fx_CSLines), findLines_);
    cs(fx_CSLayers, sizeof(fx_CSLayers), makeLayers_);
    cs(fx_CSWindow, sizeof(fx_CSWindow), findWindow_);
    cs(fx_CSBars, sizeof(fx_CSBars), makeBars_);
    cs(fx_CSChoose, sizeof(fx_CSChoose), choose_);
    cs(fx_CSSmooth, sizeof(fx_CSSmooth), smooth_);
    cs(fx_CSCheck, sizeof(fx_CSCheck), check_);
    cs(fx_CSCut, sizeof(fx_CSCut), cut_);
    cs(fx_CSSplat, sizeof(fx_CSSplat), splat_);
    cs(fx_CSResolve, sizeof(fx_CSResolve), resolve_);
    cs(fx_CSLook, sizeof(fx_CSLook), makeLook_);
    cs(fx_CSLeanFirst, sizeof(fx_CSLeanFirst), leanFirst_);
    cs(fx_CSLean, sizeof(fx_CSLean), lean_);
    cs(fx_CSLeanLast, sizeof(fx_CSLeanLast), leanLast_);
    check(dev->CreateVertexShader(fx_VSFull, sizeof(fx_VSFull), nullptr, &vs_));
    check(dev->CreatePixelShader(fx_PSBlend, sizeof(fx_PSBlend), nullptr, &blend_));
    static_assert(kLeanLayers <= kMaxLeanLayers, "raise kMaxLeanLayers");
    const float* weights = kLeanWeights;  // each layer: biases, then weights, as the shader expects them
    for (int i = 0; i < kLeanLayers; ++i) {
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = kLeanLayerSize[i] * sizeof(float);
        d.Usage = D3D11_USAGE_IMMUTABLE;
        d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        const D3D11_SUBRESOURCE_DATA init{weights, 0, 0};
        check(dev->CreateBuffer(&d, &init, &weights_[i]));
        weights += kLeanLayerSize[i];
    }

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
         MakeBuf(kGuesses * 40, guesses_) && MakeBuf(144, ground_) &&
         MakeBuf(16 + 2 * 512 * 8, counts_);
    for (auto& a : asked_) {
        const D3D11_BUFFER_DESC d{4, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0, 0};
        ok = ok && SUCCEEDED(dev->CreateBuffer(&d, nullptr, &a));
    }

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

bool FrameGen::MakeTex(UINT w, UINT h, DXGI_FORMAT fmt, Tex& out, bool mips) {
    out = Tex();
    D3D11_TEXTURE2D_DESC d{};
    d.Width = out.w = w;
    d.Height = out.h = h;
    d.MipLevels = d.ArraySize = d.SampleDesc.Count = 1;
    d.Format = fmt;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    if (mips) {
        d.MipLevels = 0;
        d.BindFlags |= D3D11_BIND_RENDER_TARGET;
        d.MiscFlags = D3D11_RESOURCE_MISC_GENERATE_MIPS;
    }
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
    for (int i = 0; i < 2; ++i)
        ok = ok && color(pair_[i], pairSrv_[i]) &&
             SUCCEEDED(dev_->CreateRenderTargetView(pair_[i].Get(), nullptr, pairRtv_[i].ReleaseAndGetAddressOf()));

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
    ok = ok && MakeTex(pyramid_[0][0].w, pyramid_[0][0].h, DXGI_FORMAT_R8G8B8A8_UNORM, cover_) &&
         MakeTex(pyramid_[0][0].w, pyramid_[0][0].h, DXGI_FORMAT_R8G8B8A8_UNORM, overlayRaw_) &&
         MakeTex((pyramid_[0][0].w + 15) / 16, (pyramid_[0][0].h + 15) / 16, DXGI_FORMAT_R16G16_FLOAT, broken_) &&
         MakeTex((pyramid_[0][1].w + 15) / 16, (pyramid_[0][1].h + 15) / 16, vec, blocks_[0]) &&
         MakeTex(blocks_[0].w, blocks_[0].h, vec, blocks_[1]) &&
         MakeTex(blocks_[0].w, blocks_[0].h, vec, blocks_[2]) &&
         MakeTex(pyramid_[0][0].w, pyramid_[0][0].h, DXGI_FORMAT_R8G8B8A8_UNORM, layers_[0]) &&
         MakeTex(pyramid_[0][0].w, pyramid_[0][0].h, DXGI_FORMAT_R8G8B8A8_UNORM, layers_[1]) &&
         MakeTex(pyramid_[0][0].w, pyramid_[0][0].h, DXGI_FORMAT_R8G8B8A8_UNORM, layers_[2]) &&
         MakeTex(pyramid_[0][0].w, pyramid_[0][0].h, DXGI_FORMAT_R8G8B8A8_UNORM, chosen_[0]) &&
         MakeTex(pyramid_[0][0].w, pyramid_[0][0].h, DXGI_FORMAT_R8G8B8A8_UNORM, chosen_[1]) &&
         MakeBuf(std::max(pyramid_[0][0].w, pyramid_[0][0].h) * 12, window_);
    if (ok) {
        const UINT gw = pyramid_[0][1].w, gh = pyramid_[0][1].h;
        for (int i = 0; i < 2; ++i)
            ok = ok && MakeTex(gw, gh, vec, raw_[i]) && MakeTex(gw, gh, vec, flowTex_[i]) &&
                 MakeTex(gw, gh, DXGI_FORMAT_R32_UINT, splats_[i]);
        ok = ok && MakeTex(gw, gh, vec, mid_) && MakeTex(gw, gh, vec, midRaw_);
        for (Tex& t : tint_) ok = ok && MakeTex(gw, gh, DXGI_FORMAT_R16G16_FLOAT, t, true);
        for (Tex& t : look_) ok = ok && MakeTex(gw, gh, vec, t);
        for (auto& set : feature_)
            for (Tex& t : set) ok = ok && MakeTex(gw, gh, vec, t);
        ok = ok && MakeTex(gw, gh, DXGI_FORMAT_R16_FLOAT, leanMap_);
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
    ID3D11UnorderedAccessView* noUav[kMaxOutputs] = {};
    ctx_->CSSetShader(cs, nullptr, 0);
    ctx_->CSSetConstantBuffers(0, 1, params_.GetAddressOf());
    ctx_->CSSetSamplers(0, 1, linear_.GetAddressOf());
    ctx_->CSSetUnorderedAccessViews(0, UINT(out.size()), out.begin(), nullptr);
    ctx_->CSSetShaderResources(0, UINT(in.size()), in.begin());
    if (groupsX) ctx_->Dispatch(groupsX, groupsY, 1);
    else ctx_->Dispatch((grid.w + 7) / 8, (grid.h + 7) / 8, 1);
    ctx_->CSSetShaderResources(0, kMaxInputs, noSrv);
    ctx_->CSSetUnorderedAccessViews(0, kMaxOutputs, noUav, nullptr);
}

// In a game the menu steps would find nothing, but asking for them takes time too. So
// they only run while enough of the picture stands still, as it does before a menu moves.
void FrameGen::LookForMenu() {
    if (menuFor_ > 0) --menuFor_;
    for (int i = 0; i < 4; ++i) {
        D3D11_MAPPED_SUBRESOURCE m{};
        if (!pending_[i] || FAILED(ctx_->Map(asked_[i].Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m)) || !m.pData) continue;
        if (*static_cast<const UINT*>(m.pData)) menuFor_ = std::max(menuFor_, 120);
        ctx_->Unmap(asked_[i].Get(), 0);
        pending_[i] = false;
    }
    if (!pending_[askNow_]) {
        const D3D11_BOX part{136, 0, 0, 140, 1, 1};
        ctx_->CopySubresourceRegion(asked_[askNow_].Get(), 0, 0, 0, 0, ground_.buf.Get(), 0, &part);
        pending_[askNow_] = true;
        askNow_ = (askNow_ + 1) % 4;
    }
    menu_ = menuFor_ > 0;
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
             {moving[0].uav.Get(), overlayRaw_.uav.Get()});
    Dispatch(findBroken_.Get(), m, broken_, {nullptr, nullptr, overlayRaw_.srv.Get()}, {broken_.uav.Get()});
    Dispatch(settle_.Get(), m, cover_, {nullptr, nullptr, overlayRaw_.srv.Get(), broken_.srv.Get()},
             {nullptr, overlay_[overlayNow_].uav.Get()});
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
        p.tintLevel = float(l - 1);
        p.flags = (top ? kCoarsest : 0) | (hasPrevFlow_ ? kTemporal : 0) | (l == 2 || l == 3 ? kWide : 0);
        for (int d = 0; d < 2; ++d) {
            UseTints(src[d], dst[d]);
            Dispatch(flow_.Get(), p, grid,
                     {pyramid_[src[d]][l].srv.Get(), pyramid_[dst[d]][l].srv.Get(),
                      top ? nullptr : level_[d][l + 1].srv.Get(), flowTex_[d].srv.Get(), moving[l].srv.Get()},
                     {temp_[d][l].uav.Get()});
        }
        for (int d = 0; d < 2; ++d)
            Dispatch(median_.Get(), p, grid, {nullptr, nullptr, temp_[d][l].srv.Get()}, {level_[d][l].uav.Get()});
        Agree(agree_.Get(), p, grid, l, level_[0][l], level_[1][l], prev, next, kCoarseStrides);
    }
    Params p{};
    p.lumaSize[0] = float(pyramid_[0][0].w);
    p.lumaSize[1] = float(pyramid_[0][0].h);
    p.cell = base_ * 2;
    p.texel = base_;
    for (int d = 0; d < 2; ++d) {
        UseTints(src[d], dst[d]);
        Dispatch(flowFine_.Get(), p, mid_,
                 {pyramid_[src[d]][0].srv.Get(), pyramid_[dst[d]][0].srv.Get(), level_[d][1].srv.Get(), nullptr,
                  moving[0].srv.Get()},
                 {temp_[d][1].uav.Get()});
    }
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
            UseTints(src[d], dst[d]);
            const Tex &from = i & 1 ? temp_[d][scratch] : *flow[d], &to = i & 1 ? *flow[d] : temp_[d][scratch];
            Dispatch(cs, p, grid,
                     {pyramid_[src[d]][level].srv.Get(), pyramid_[dst[d]][level].srv.Get(), from.srv.Get(), nullptr,
                      movingTex_[level].srv.Get()},
                     {to.uav.Get()});
        }
        ++i;
    }
}

// The colors of the frame worked from and the one it's compared with. They stay
// bound over many passes, so not among each one's inputs.
void FrameGen::UseTints(int src, int dst) {
    ID3D11ShaderResourceView* srv[2] = {src < 0 ? nullptr : tint_[src].srv.Get(), dst < 0 ? nullptr : tint_[dst].srv.Get()};
    ctx_->CSSetShaderResources(kMaxInputs, 2, srv);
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
    Dispatch(makeTint_.Get(), Params{}, tint_[cur_], {colorSrv_[cur_].Get()}, {tint_[cur_].uav.Get()});
    ctx_->GenerateMips(tint_[cur_].srv.Get());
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
            Dispatch(trust_.Get(), p, mid_, {nullptr, nullptr, raw_[d].srv.Get(), raw_[d ^ 1].srv.Get(),
                      movingTex_[0].srv.Get(), flowTex_[d].srv.Get()},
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
            const float nothing[4] = {};
            // Is this a menu?
            if (d == 0) {
                const UINT none[4] = {};
                ctx_->ClearUnorderedAccessViewUint(counts_.uav.Get(), none);
                Dispatch(count_.Get(), p, mid_, {nullptr, nullptr, trusted[1].srv.Get(), nullptr, movingTex_[0].srv.Get()}, {counts_.uav.Get()});
                Dispatch(findMenu_.Get(), p, mid_, {counts_.srv.Get()}, {ground_.uav.Get()}, 1);
            }
            Dispatch(makeBlocks_.Get(), p, blocks_[0],
                     {nullptr, nullptr, trusted[1].srv.Get(), nullptr, movingTex_[0].srv.Get(), nullptr, nullptr, nullptr, nullptr, nullptr,
                      ground_.srv.Get()},
                     {blocks_[0].uav.Get()});
            ctx_->ClearUnorderedAccessViewFloat(blocks_[1 + d].uav.Get(), nothing);
            Dispatch(findLines_.Get(), p, blocks_[1 + d], {blocks_[0].srv.Get()}, {blocks_[1 + d].uav.Get(), ground_.uav.Get()},
                     std::max(blocks_[1].w, blocks_[1].h));
            UseTints(d ? cur_ : prev, d ? prev : cur_);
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
                      raw_[d ^ 1].srv.Get(), movingTex_[0].srv.Get(), level(1), level(3), level(4), level(5), blocks_[1 + d].srv.Get(), ground_.srv.Get(),
                      area[std::min(4, top)].srv.Get(), area[std::min(6, top)].srv.Get(), overlay_[overlayNow_].srv.Get()},
                     {area[1].uav.Get()});
            // Specks left over from all those decisions.
            Dispatch(median_.Get(), p, mid_, {nullptr, nullptr, area[1].srv.Get()}, {trusted[1].uav.Get()});
            Dispatch(median_.Get(), p, mid_, {nullptr, nullptr, trusted[1].srv.Get()}, {flowTex_[d].uav.Get()});
        }
        // The layers of a menu, for drawing.
        p.flags = 0;
        UseTints(prev, cur_);
        LookForMenu();
        if (menu_) {
            Dispatch(makeLayers_.Get(), p, layers_[0],
                     {pyramid_[prev][0].srv.Get(), pyramid_[cur_][0].srv.Get(), blocks_[1].srv.Get(), blocks_[2].srv.Get(), window_.srv.Get(),
                      nullptr, nullptr, nullptr, nullptr, nullptr, ground_.srv.Get()},
                     {layers_[0].uav.Get(), layers_[1].uav.Get()});
            Dispatch(findWindow_.Get(), p, layers_[0],
                     {layers_[0].srv.Get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ground_.srv.Get()},
                     {window_.uav.Get()}, 60, (std::max(layers_[0].w, layers_[0].h) + 59) / 60);
            Dispatch(makeBars_.Get(), p, layers_[2],
                     {layers_[1].srv.Get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ground_.srv.Get()},
                     {layers_[2].uav.Get()});
        }
        const UINT zero[4] = {};
        ctx_->ClearUnorderedAccessViewUint(stats_.uav.Get(), zero);
        Dispatch(cut_.Get(), p, mid_, {nullptr, nullptr, flowTex_[0].srv.Get(), nullptr, movingTex_[0].srv.Get()},
                 {stats_.uav.Get()});
        UseTints(-1, -1);
        hasPrevFlow_ = true;
    }
    flowTimer_.End(ctx_.Get());
    return true;
}

// One picture, drawn by a pixel shader over the whole frame.
void FrameGen::DrawFull(ID3D11PixelShader* ps, std::initializer_list<ID3D11ShaderResourceView*> in,
                        std::initializer_list<ID3D11RenderTargetView*> out) {
    ID3D11ShaderResourceView* none[kMaxInputs] = {};
    const D3D11_VIEWPORT vp = {0, 0, float(w_), float(h_), 0, 1};
    ctx_->OMSetRenderTargets(UINT(out.size()), out.begin(), nullptr);
    ctx_->OMSetBlendState(nullptr, nullptr, 0xffffffff);
    ctx_->RSSetState(nullptr);
    ctx_->RSSetViewports(1, &vp);
    ctx_->IASetInputLayout(nullptr);
    ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx_->VSSetShader(vs_.Get(), nullptr, 0);
    ctx_->PSSetShader(ps, nullptr, 0);
    ctx_->PSSetConstantBuffers(0, 1, params_.GetAddressOf());  // still as in the last Dispatch
    ctx_->PSSetSamplers(0, 1, linear_.GetAddressOf());
    ctx_->PSSetShaderResources(0, UINT(in.size()), in.begin());
    ctx_->Draw(3, 0);
    ctx_->PSSetShaderResources(0, UINT(in.size()), none);
    ctx_->OMSetRenderTargets(0, nullptr, nullptr);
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
    p.flags = (fast_ ? kFastWarp : 0) | (menu_ ? kMenu : 0);
    const int wide = std::min(levels_ - 1, 5);  // still there from the last Push
    Dispatch(splat_.Get(), p, mid_,
             {nullptr, nullptr, flowTex_[0].srv.Get(), flowTex_[1].srv.Get(), nullptr, nullptr, nullptr, nullptr,
              temp_[0][wide].srv.Get(), temp_[1][wide].srv.Get()},
             {nullptr, splats_[0].uav.Get(), splats_[1].uav.Get()});
    UseTints(prev, cur_);
    Dispatch(resolve_.Get(), p, mid_,
             {pyramid_[prev][0].srv.Get(), pyramid_[cur_][0].srv.Get(), flowTex_[0].srv.Get(), flowTex_[1].srv.Get(),
              splats_[0].srv.Get(), splats_[1].srv.Get(), nullptr, nullptr, temp_[0][wide].srv.Get(),
              temp_[1][wide].srv.Get(), ground_.srv.Get(), nullptr, nullptr, overlay_[overlayNow_].srv.Get()},
             {midRaw_.uav.Get()});
    UseTints(-1, -1);

    if (menu_) {  // what stands still, and what slides
        Dispatch(choose_.Get(), p, chosen_[0],
                 {colorSrv_[prev].Get(), colorSrv_[cur_].Get(), nullptr, nullptr, nullptr, layers_[0].srv.Get(), layers_[1].srv.Get(),
                  layers_[2].srv.Get(), nullptr, nullptr, ground_.srv.Get()}, {chosen_[0].uav.Get()});
        Dispatch(smooth_.Get(), p, chosen_[1],
                 {chosen_[0].srv.Get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ground_.srv.Get()},
                 {chosen_[1].uav.Get()});
    }
    Dispatch(medianMid_.Get(), p, mid_, {nullptr, nullptr, midRaw_.srv.Get()}, {mid_.uav.Get()});
    // Both frames moved to this moment, then the network picks between them.
    DrawFull(warp_.Get(), {colorSrv_[prev].Get(), colorSrv_[cur_].Get(), mid_.srv.Get(), stats_.srv.Get(), cover_.srv.Get(),
                           chosen_[1].srv.Get(), nullptr, nullptr, nullptr, nullptr, ground_.srv.Get()},
             {pairRtv_[0].Get(), pairRtv_[1].Get()});
    ID3D11ShaderResourceView *a = pairSrv_[0].Get(), *b = pairSrv_[1].Get();
    if (!fast_) {
        const Tex(&l)[4] = look_;
        Dispatch(makeLook_.Get(), p, mid_, {a, b, mid_.srv.Get()},
                 {l[0].uav.Get(), l[1].uav.Get(), l[2].uav.Get(), l[3].uav.Get()});
        for (int i = 0; i < kLeanLayers; ++i) {
            const Tex(&from)[2] = feature_[i & 1], (&to)[2] = feature_[~i & 1];
            p.stride = kLeanStride[i];
            ctx_->CSSetConstantBuffers(1, 1, weights_[i].GetAddressOf());
            if (i == 0)
                Dispatch(leanFirst_.Get(), p, mid_, {nullptr, nullptr, nullptr, nullptr, l[0].srv.Get(), l[1].srv.Get(),
                                                     l[2].srv.Get(), l[3].srv.Get()}, {to[0].uav.Get(), to[1].uav.Get()});
            else if (i < kLeanLayers - 1)
                Dispatch(lean_.Get(), p, mid_, {nullptr, nullptr, nullptr, nullptr, from[0].srv.Get(), from[1].srv.Get()},
                         {to[0].uav.Get(), to[1].uav.Get()});
            else
                Dispatch(leanLast_.Get(), p, leanMap_, {a, nullptr, nullptr, nullptr, from[0].srv.Get(), from[1].srv.Get()},
                         {leanMap_.uav.Get()});
        }
    }
    DrawFull(blend_.Get(), {a, b, leanMap_.srv.Get()}, {outRtv_.Get()});
    warpTimer_.End(ctx_.Get());
    return outSrv_.Get();
}
