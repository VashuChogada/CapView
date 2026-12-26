#pragma once
#include "common.h"
#include "video.h"
#include "ui.h"
#include "framegen.h"
#include "neural.h"
#include "pacing.h"
#include <d3d11.h>
#include <dxgi1_5.h>
#include <d2d1.h>
#include <dwrite.h>
#include <thread>
#include <mutex>
#include <atomic>
#include <deque>

enum class Scaling { Sharp = 0, Smooth = 1, Pixel = 2, Enhanced = 3, Neural = 4 };

// Direct3D 11 presenter running on its own thread. Every new frame is uploaded,
// converted to RGB on the GPU and presented immediately (no frame queue). With
// smooth motion on, it instead draws a generated frame at every monitor refresh.
class Renderer {
public:
    bool Init(HWND hwnd);
    void Shutdown();

    // All of these are safe to call from any thread.
    void SubmitFrame(Frame&& f);  // newest frame wins
    void Resize();
    void SetStatus(const std::wstring& title, const std::wstring& subtitle);  // shown when there's no video
    void ShowOsd(const std::wstring& text);
    void SetOptions(bool keepAspect, bool allowTearing, Scaling scaling, float sharpness, int aiHeight, bool smoothMotion);
    void SetUi(const UiState& ui);
    void ClearVideo();
    void RequestScreenshot();
    // Seconds the picture trails because of smooth motion, so sound can wait for it.
    float PictureDelay() const { return pictureDelay_; }

private:
    // Everything other threads can change; the render thread copies it each pass.
    struct Shared {
        Frame frame;
        bool resize = false, clear = false, screenshot = false;
        std::wstring title, sub, osd;
        ULONGLONG osdUntil = 0;
        bool keepAspect = true, tearing = false, smooth = false;
        Scaling scaling = Scaling::Sharp;
        float sharpness = 0.7f;  // 0..1, for Enhanced and Neural
        int aiHeight = 0;        // lines the neural network's picture should have, 0 = match the window
        UiState ui;
    };
    template <class F> void Update(F&& change);

    void Run();
    bool CreateDevice();
    bool CreateSizeDependent();
    void ReleaseSizeDependent();
    void ReleaseTextures();
    bool EnsureTextures(UINT w, UINT h, PixFmt fmt);
    bool Upload(const Frame& f, bool* duplicate);
    bool SameAsLast(const BYTE* scan0, LONG pitch, UINT rowBytes, UINT rows);
    void TakeFrame(const Frame& f, double now);
    void QueueFrame(double time);
    void UpdateSmooth(double now);
    void StopSmooth();
    void CountSmooth(double now);
    ID3D11ShaderResourceView* SmoothPicture(double now);
    double RefreshPeriod() const;
    void FollowMonitor();
    void WaitForRefresh();
    void DrawPass(ID3D11RenderTargetView* rtv, const D3D11_VIEWPORT& vp, ID3D11PixelShader* ps,
                  ID3D11ShaderResourceView* srv0, ID3D11ShaderResourceView* srv1, ID3D11SamplerState* sampler);
    void Draw(float osdAlpha, double now);
    void DrawVideo(ID3D11ShaderResourceView* video, const D3D11_VIEWPORT& vp);
    void SetParams(float srcW, float srcH, float dstW, float dstH);
    D3D11_VIEWPORT VideoArea() const;
    void UpdatePicture(double now, bool newFrame);
    void FitNeural(double now);
    void DrawOverlay(float osdAlpha);
    void DrawBar();
    void DrawStats();
    void DrawRecording();
    void DrawText(const std::wstring& text, IDWriteTextFormat* fmt, float l, float t, float r, float b,
                  D2D1_COLOR_F color);
    void DrawPill(const std::wstring& text, IDWriteTextFormat* fmt, float x, float y, float alpha, bool alignRight);
    void SaveScreenshot();
    void WriteScreenshot(const std::vector<BYTE>& pixels, UINT w, UINT h, UINT pitch);
    void RecoverDevice();

    HWND hwnd_ = nullptr;
    std::thread thread_, screenshotThread_;
    HANDLE wake_ = nullptr;
    std::atomic<bool> stop_{false};
    std::atomic<float> pictureDelay_{0};
    std::mutex mutex_;
    Shared shared_;

    // Render-thread state.
    Shared cur_;
    bool hasVideo_ = false;
    float barAlpha_ = 1.0f;
    ULONGLONG lastTick_ = 0;
    float scale_ = 1.0f, fontScale_ = 0;
    UINT bbW_ = 0, bbH_ = 0;
    UINT texW_ = 0, texH_ = 0;
    PixFmt texFmt_ = PixFmt::None;
    bool tearingSupported_ = false;
    UINT swapFlags_ = 0;
    UINT frameCount_ = 0, drawCount_ = 0;
    ULONGLONG fpsStart_ = 0;
    float fps_ = 0, drawFps_ = 0;

    // The current video frame: converted_, or the neural network's version of it.
    ID3D11Texture2D* picture_ = nullptr;
    ID3D11ShaderResourceView* pictureSrv_ = nullptr;
    NeuralScaler neural_;
    bool neuralOn_ = false, neuralFailed_ = false, neuralTooSlow_ = false;
    double neuralSince_ = 0;
    ComPtr<ID3D11Texture2D> fitted_;  // the doubled picture brought to the chosen resolution
    ComPtr<ID3D11ShaderResourceView> fittedSrv_;
    ComPtr<ID3D11RenderTargetView> fittedRtv_;
    UINT fitW_ = 0, fitH_ = 0, wishW_ = 0, wishH_ = 0;
    double wishSince_ = 0;

    // Smooth motion (frame generation).
    struct Queued {
        ComPtr<ID3D11Texture2D> tex;
        double time = 0;
    };
    FrameGen gen_;
    FramePacer pacer_;
    std::deque<Queued> queue_;                // arrived, but not due yet
    std::vector<ComPtr<ID3D11Texture2D>> spare_;
    std::vector<BYTE> lastRows_;              // sparse copy of the last picture, to spot repeats
    bool smoothOn_ = false, smoothActive_ = false, smoothTooSlow_ = false;
    UINT refreshDivider_ = 1;                 // draw every Nth refresh; 2 on slow GPUs
    float sourceFps_ = 0;
    bool pacerStale_ = true;
    double timeA_ = 0, timeB_ = 0, lastFrameTime_ = 0, checkAt_ = 0, refresh_ = 1.0 / 60;

    HMONITOR monitor_ = nullptr;   // the one the window is on
    ComPtr<IDXGIOutput> vblank_;   // and its refreshes; null = Windows sets the pace
    int shortWaits_ = 0;           // refreshes in a row that came at once

    // What smooth motion did since the last line in the log.
    struct SmoothStats {
        double since = 0, lastDraw = 0, rateMin = 1e9, rateMax = 0;
        UINT drawn = 0;    // refreshes that got a picture
        UINT missed = 0;   // refreshes that passed without one
        UINT late = 0;     // drawn, but the next video frame wasn't there in time
        UINT repeats = 0;  // video frames that repeated the last picture
        UINT dropped = 0;  // video frames skipped because we fell behind
    } smoothStats_;
    UINT missedLately_ = 0;  // same as missed, since the last look at the GPU load
    int struggles_ = 0;      // how many looks in a row it was too much
    bool stillPicture_ = false;

    ComPtr<ID3D11Device> dev_;
    ComPtr<ID3D11DeviceContext> ctx_;
    ComPtr<IDXGISwapChain1> swap_;
    HANDLE swapReady_ = nullptr;  // signalled when the monitor can take another frame
    ComPtr<ID3D11RenderTargetView> rtv_;
    ComPtr<ID3D11VertexShader> vs_;
    ComPtr<ID3D11PixelShader> psYuy2_, psNv12_, psRgb_, psCopy_, psBicubic_, psUpscale_, psSharpen_, psShrink_;
    ComPtr<ID3D11SamplerState> linear_, point_;
    ComPtr<ID3D11Buffer> params_;
    // upload_ holds packed pixels (YUY2/RGB32) or the NV12 luma plane; uploadUV_ the
    // NV12 chroma plane. Every format is converted into converted_ (RGB, video size).
    ComPtr<ID3D11Texture2D> upload_, uploadUV_, converted_;
    ComPtr<ID3D11ShaderResourceView> uploadSrv_, uploadUVSrv_, convertedSrv_;
    ComPtr<ID3D11RenderTargetView> convertedRtv_;
    ComPtr<ID3D11Texture2D> scaled_;  // enlarged but not yet sharpened (Enhanced scaling)
    ComPtr<ID3D11ShaderResourceView> scaledSrv_;
    ComPtr<ID3D11RenderTargetView> scaledRtv_;
    UINT scaledW_ = 0, scaledH_ = 0;

    ComPtr<ID2D1Factory> d2d_;
    ComPtr<IDWriteFactory> dwrite_;
    ComPtr<ID2D1RenderTarget> d2dTarget_;
    ComPtr<ID2D1SolidColorBrush> brush_;
    ComPtr<IDWriteTextFormat> titleFmt_, bodyFmt_, smallFmt_, osdFmt_, iconFmt_, bigIconFmt_;
    std::wstring iconFont_;
};
