#pragma once
#include "common.h"
#include <mfidl.h>
#include <mftransform.h>

// Decodes the JPEG pictures of a capture card with Windows' own decoder. Media
// Foundation's reader would do the same by itself, but then nobody gets to see
// the original pictures, which are what a recording should hold.
class JpegDecoder {
public:
    HRESULT Open(IMFMediaType* input);  // as the card describes its pictures
    HRESULT Decode(IMFSample* in, ComPtr<IMFSample>& out);
    IMFMediaType* OutputType() const { return output_.Get(); }

private:
    HRESULT ChooseOutput();
    HRESULT NewSample(ComPtr<IMFSample>& out);

    ComPtr<IMFTransform> mft_;
    ComPtr<IMFMediaType> output_;
    MFT_OUTPUT_STREAM_INFO info_{};
    std::vector<ComPtr<IMFSample>> pool_;  // reused once nobody else holds them
};
