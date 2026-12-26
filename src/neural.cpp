#include "neural.h"
#include "neural_weights.h"

// Compiled from neural.hlsl by build.bat.
#include "fx_CSNetFirst.h"
#include "fx_CSNet.h"
#include "fx_CSNetLast.h"

bool NeuralScaler::Init(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
    Release();
    if (dev->GetFeatureLevel() < D3D_FEATURE_LEVEL_11_0) return false;
    static_assert(kNetLayers <= kMaxLayers, "raise kMaxLayers");
    dev_ = dev;
    ctx_ = ctx;
    bool ok = SUCCEEDED(dev->CreateComputeShader(fx_CSNetFirst, sizeof(fx_CSNetFirst), nullptr, &first_)) &&
              SUCCEEDED(dev->CreateComputeShader(fx_CSNet, sizeof(fx_CSNet), nullptr, &hidden_)) &&
              SUCCEEDED(dev->CreateComputeShader(fx_CSNetLast, sizeof(fx_CSNetLast), nullptr, &last_));
    const float* data = kNetWeights;  // each layer: 16 biases, then its weights, as the shader expects them
    for (int i = 0; i < kNetLayers && ok; ++i) {
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = kNetLayerSize[i] * sizeof(float);
        d.Usage = D3D11_USAGE_IMMUTABLE;
        d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        const D3D11_SUBRESOURCE_DATA init{data, 0, 0};
        ok = SUCCEEDED(dev->CreateBuffer(&d, &init, &weights_[i]));
        data += kNetLayerSize[i];
    }
    timer_.Create(dev);
    if (!ok) {
        Log(L"neural: setup failed");
        Release();
    }
    return ready_ = ok;
}

bool NeuralScaler::EnsureTextures(UINT w, UINT h) {
    if (w == w_ && h == h_) return true;
    w_ = h_ = 0;
    D3D11_TEXTURE2D_DESC d{};
    d.Width = w;
    d.Height = h;
    d.MipLevels = d.ArraySize = d.SampleDesc.Count = 1;
    d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    for (int s = 0; s < 2; ++s)
        for (int g = 0; g < kGroups; ++g) {
            ComPtr<ID3D11Texture2D> tex;
            if (FAILED(dev_->CreateTexture2D(&d, nullptr, &tex)) ||
                FAILED(dev_->CreateShaderResourceView(tex.Get(), nullptr, srv_[s][g].ReleaseAndGetAddressOf())) ||
                FAILED(dev_->CreateUnorderedAccessView(tex.Get(), nullptr, uav_[s][g].ReleaseAndGetAddressOf())))
                return false;
        }
    d.Width = w * 2;
    d.Height = h * 2;
    d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    if (FAILED(dev_->CreateTexture2D(&d, nullptr, result_.ReleaseAndGetAddressOf())) ||
        FAILED(dev_->CreateShaderResourceView(result_.Get(), nullptr, resultSrv_.ReleaseAndGetAddressOf())) ||
        FAILED(dev_->CreateUnorderedAccessView(result_.Get(), nullptr, resultUav_.ReleaseAndGetAddressOf())))
        return false;
    w_ = w;
    h_ = h;
    Log(L"neural: %ux%u -> %ux%u", w, h, w * 2, h * 2);
    return true;
}

ID3D11Texture2D* NeuralScaler::Run(ID3D11ShaderResourceView* frame, UINT w, UINT h) {
    if (!ready_ || !EnsureTextures(w, h)) return nullptr;
    timer_.Begin(ctx_.Get());
    ctx_->OMSetRenderTargets(0, nullptr, nullptr);  // frame was just drawn to
    for (int i = 0; i < kNetLayers; ++i) {
        const bool first = i == 0, last = i == kNetLayers - 1;
        ID3D11ShaderResourceView* in[1 + kGroups] = {frame};
        ID3D11UnorderedAccessView* out[kGroups] = {};
        for (int g = 0; g < kGroups; ++g) {
            if (!first) in[1 + g] = srv_[(i + 1) & 1][g].Get();
            if (!last) out[g] = uav_[i & 1][g].Get();
        }
        if (last) out[0] = resultUav_.Get();
        ctx_->CSSetShader((first ? first_ : last ? last_ : hidden_).Get(), nullptr, 0);
        ctx_->CSSetConstantBuffers(0, 1, weights_[i].GetAddressOf());
        ctx_->CSSetUnorderedAccessViews(0, kGroups, out, nullptr);
        ctx_->CSSetShaderResources(0, 1 + kGroups, in);
        ctx_->Dispatch((w + 7) / 8, (h + 7) / 8, 1);
        ID3D11ShaderResourceView* noSrv[1 + kGroups] = {};
        ID3D11UnorderedAccessView* noUav[kGroups] = {};
        ctx_->CSSetShaderResources(0, 1 + kGroups, noSrv);
        ctx_->CSSetUnorderedAccessViews(0, kGroups, noUav, nullptr);
    }
    timer_.End(ctx_.Get());
    return result_.Get();
}
