#pragma once
#include "common.h"
#include "gputimer.h"
#include <d3d11.h>
#include <initializer_list>

// Generates in-between frames on the GPU (see framegen.hlsl). Vendor neutral:
// needs only Direct3D feature level 11.0. Render-thread only.
class FrameGen {
public:
    bool Init(ID3D11Device* dev, ID3D11DeviceContext* ctx);  // false = this GPU can't do it
    void Release();
    bool Ready() const { return warp_ != nullptr; }

    // Adds the newest video frame and works out the motion since the previous one.
    // estimate = false skips the motion work for a frame that won't be shown.
    bool Push(ID3D11Texture2D* frame, bool estimate = true);
    void Reset() { frames_ = 0; }  // forget the history (new source, long pause)
    bool HasPair() const { return frames_ >= 2; }

    // The picture between the last two frames: 0 = older, 1 = newer. The result
    // stays valid until the next call.
    ID3D11ShaderResourceView* Render(float phase);

    void SetFast(bool fast);  // coarser motion and cheaper image, for slower GPUs
    bool Fast() const { return fast_; }
    float FlowMs() const { return flowTimer_.ms; }  // GPU time per video frame
    float WarpMs() const { return warpTimer_.ms; }  // GPU time per generated frame

private:
    struct Tex {
        ComPtr<ID3D11Texture2D> tex;
        ComPtr<ID3D11ShaderResourceView> srv;
        ComPtr<ID3D11UnorderedAccessView> uav;
        UINT w = 0, h = 0;
    };
    struct Params {  // matches the cbuffer in framegen.hlsl
        float videoSize[2], gridSize[2], lumaSize[2];
        float cell, texel, phase;
        UINT flags;
        UINT stride;
        float pad;
    };

    bool EnsureTextures(const D3D11_TEXTURE2D_DESC& src);
    bool MakeTex(UINT w, UINT h, DXGI_FORMAT fmt, Tex& out);
    void Dispatch(ID3D11ComputeShader* cs, Params p, const Tex& grid, std::initializer_list<ID3D11ShaderResourceView*> in,
                  std::initializer_list<ID3D11UnorderedAccessView*> out, UINT groupsX = 0, UINT groupsY = 1);
    void EstimateFlow(int prev, int next);
    void Agree(ID3D11ComputeShader* cs, Params p, const Tex& grid, int level, const Tex& ab, const Tex& ba, int prev,
               int next, std::initializer_list<UINT> strides);

    static constexpr int kMaxLevels = 8, kMaxInputs = 14;
    ComPtr<ID3D11Device> dev_;
    ComPtr<ID3D11DeviceContext> ctx_;
    ComPtr<ID3D11ComputeShader> lumaColor_, luma_, detail_, flow_, flowFine_, agree_, agreeFine_, moving_, makeCover_, median_, medianMid_, trust_, pull_, pick_, guess_, plane_, onGround_,
        check_, cut_, splat_, resolve_;
    ComPtr<ID3D11VertexShader> vs_;
    ComPtr<ID3D11PixelShader> warp_;
    ComPtr<ID3D11SamplerState> linear_;
    struct Buf {  // raw bytes the shaders pass on
        ComPtr<ID3D11Buffer> buf;
        ComPtr<ID3D11ShaderResourceView> srv;
        ComPtr<ID3D11UnorderedAccessView> uav;
    };
    bool MakeBuf(UINT bytes, Buf& out);
    ComPtr<ID3D11Buffer> params_;
    Buf stats_, picks_, guesses_, ground_;

    UINT w_ = 0, h_ = 0;
    float base_ = 2;  // video pixels per texel of the finest level searched
    int levels_ = 0;
    DXGI_FORMAT fmt_ = DXGI_FORMAT_UNKNOWN;
    ComPtr<ID3D11Texture2D> color_[2], out_;
    ComPtr<ID3D11ShaderResourceView> colorSrv_[2], outSrv_;
    ComPtr<ID3D11RenderTargetView> outRtv_;
    Tex overlay_[2];                                  // how surely something is HUD: now and before
    Tex cover_;                                       // the same, prepared for drawing
    Tex movingTex_[kMaxLevels];                       // how much changed between the frames, per level
    Tex lumaTex_[kMaxLevels];                         // scratch while building the pyramid
    Tex pyramid_[2][kMaxLevels];                      // what gets matched: [frame][level], level 0 = video / base_
    Tex level_[2][kMaxLevels], temp_[2][kMaxLevels];  // motion per [direction][level], and scratch
    Tex raw_[2], flowTex_[2], mid_, midRaw_, splats_[2];       // direction 0 = older to newer, 1 = back
    int cur_ = 0, frames_ = 0;
    int overlayNow_ = 0;
    bool fast_ = false, builtFast_ = false, hasPrevFlow_ = false;
    GpuTimer flowTimer_, warpTimer_;
};
