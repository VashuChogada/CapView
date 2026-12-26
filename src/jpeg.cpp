#include "jpeg.h"
#include <mfapi.h>
#include <mferror.h>
#include <algorithm>

HRESULT JpegDecoder::Open(IMFMediaType* input) {
    const MFT_REGISTER_TYPE_INFO want = {MFMediaType_Video, MFVideoFormat_MJPG};
    IMFActivate** found = nullptr;
    UINT32 count = 0;
    HRESULT hr = MFTEnumEx(MFT_CATEGORY_VIDEO_DECODER, MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_SORTANDFILTER, &want,
                           nullptr, &found, &count);
    if (FAILED(hr)) return hr;
    hr = count ? found[0]->ActivateObject(IID_PPV_ARGS(&mft_)) : MF_E_TOPO_CODEC_NOT_FOUND;
    for (UINT32 i = 0; i < count; ++i) found[i]->Release();
    CoTaskMemFree(found);
    if (FAILED(hr)) return hr;

    ComPtr<IMFAttributes> attr;
    if (SUCCEEDED(mft_->GetAttributes(&attr)) && attr) attr->SetUINT32(MF_LOW_LATENCY, TRUE);
    hr = mft_->SetInputType(0, input, 0);
    if (SUCCEEDED(hr)) hr = ChooseOutput();
    if (SUCCEEDED(hr)) hr = mft_->ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);
    if (SUCCEEDED(hr)) hr = mft_->ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
    return hr;
}

// The formats the GPU can convert, best first.
HRESULT JpegDecoder::ChooseOutput() {
    output_.Reset();
    pool_.clear();
    for (const GUID& sub : {MFVideoFormat_YUY2, MFVideoFormat_NV12, MFVideoFormat_RGB32}) {
        ComPtr<IMFMediaType> type;
        for (DWORD i = 0; SUCCEEDED(mft_->GetOutputAvailableType(0, i, type.ReleaseAndGetAddressOf())); ++i) {
            GUID g{};
            type->GetGUID(MF_MT_SUBTYPE, &g);
            if (g != sub || FAILED(mft_->SetOutputType(0, type.Get(), 0))) continue;
            output_ = type;
            return mft_->GetOutputStreamInfo(0, &info_);
        }
    }
    return MF_E_INVALIDMEDIATYPE;
}

HRESULT JpegDecoder::NewSample(ComPtr<IMFSample>& out) {
    for (auto& s : pool_) {
        s->AddRef();
        if (s->Release() == 1) {  // only the pool has it
            out = s;
            ComPtr<IMFMediaBuffer> buffer;
            return SUCCEEDED(out->GetBufferByIndex(0, &buffer)) ? buffer->SetCurrentLength(0) : E_FAIL;
        }
    }
    ComPtr<IMFMediaBuffer> buffer;
    HRESULT hr = MFCreateSample(out.ReleaseAndGetAddressOf());
    if (SUCCEEDED(hr)) hr = MFCreateAlignedMemoryBuffer(info_.cbSize, std::max(info_.cbAlignment, DWORD(64)) - 1, &buffer);
    if (SUCCEEDED(hr)) hr = out->AddBuffer(buffer.Get());
    if (SUCCEEDED(hr) && pool_.size() < 8) pool_.push_back(out);
    return hr;
}

HRESULT JpegDecoder::Decode(IMFSample* in, ComPtr<IMFSample>& out) {
    out.Reset();
    HRESULT hr = mft_->ProcessInput(0, in, 0);
    if (FAILED(hr)) return hr;
    for (int tries = 0; tries < 3; ++tries) {
        MFT_OUTPUT_DATA_BUFFER data{};
        ComPtr<IMFSample> sample;
        if (!(info_.dwFlags & (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES)))
            if (FAILED(hr = NewSample(sample))) return hr;
        data.pSample = sample.Get();
        DWORD status = 0;
        hr = mft_->ProcessOutput(0, 1, &data, &status);
        if (!sample) sample.Attach(data.pSample);
        if (data.pEvents) data.pEvents->Release();
        if (hr == MF_E_TRANSFORM_STREAM_CHANGE) {
            if (FAILED(hr = ChooseOutput())) return hr;
            continue;
        }
        if (SUCCEEDED(hr)) out = sample;
        return hr;
    }
    return hr;
}
