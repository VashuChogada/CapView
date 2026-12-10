#pragma once
#include "common.h"
#include "gputimer.h"
#include <d3d11.h>

// Cleans up and doubles a video frame with a small neural network (see
// neural.hlsl). Vendor neutral: needs only Direct3D feature level 11.0.
// Render-thread only.
class NeuralScaler {
public:
    bool Init(ID3D11Device* dev, ID3D11DeviceContext* ctx);  // false = this GPU can't do it
    void Release() { *this = NeuralScaler(); }
    bool Ready() const { return ready_; }

    // Returns the frame at twice its size, valid until the next call; null on failure.
    ID3D11Texture2D* Run(ID3D11ShaderResourceView* frame, UINT w, UINT h);
    ID3D11Texture2D* Result() const { return result_.Get(); }
    ID3D11ShaderResourceView* ResultSrv() const { return resultSrv_.Get(); }
    float Ms() const { return timer_.ms; }  // GPU time per frame

private:
    static constexpr int kGroups = 4, kMaxLayers = 10;  // 4 textures x RGBA = 16 channels
    bool EnsureTextures(UINT w, UINT h);

    ComPtr<ID3D11Device> dev_;
    ComPtr<ID3D11DeviceContext> ctx_;
    ComPtr<ID3D11ComputeShader> first_, hidden_, last_;
    ComPtr<ID3D11Buffer> weights_[kMaxLayers];
    ComPtr<ID3D11ShaderResourceView> srv_[2][kGroups];  // layers bounce between two sets
    ComPtr<ID3D11UnorderedAccessView> uav_[2][kGroups], resultUav_;
    ComPtr<ID3D11Texture2D> result_;
    ComPtr<ID3D11ShaderResourceView> resultSrv_;
    UINT w_ = 0, h_ = 0;
    bool ready_ = false;
    GpuTimer timer_;
};
