// "AI" scaling: a small neural network that undoes what cheap capture cards do
// to the picture (JPEG blocks and noise, sharpening halos, soft edges) while
// doubling its size. Trained for this app; weights are in neural_weights.h.
// Plain compute shaders (feature level 11.0), so it runs on any GPU vendor.
//
// CSNet FIRST -> CSNet (hidden layers) -> CSNet LAST, all at video size; the
// last layer writes four output pixels for each video pixel.

#define CHANNELS 16
#define GROUPS (CHANNELS / 4)

#ifdef FIRST
#define IN_CHANNELS 3
#else
#define IN_CHANNELS CHANNELS
#endif
#ifdef LAST
#define OUT_GROUPS 1
#else
#define OUT_GROUPS GROUPS
#endif

// One row of output weights per (neighbour, input channel).
cbuffer Weights : register(b0) {
    float4 bias[4];
    float4 weight[9 * IN_CHANNELS * OUT_GROUPS];
};

Texture2D<float4> color : register(t0);  // the video frame
Texture2D<float4> feature[GROUPS] : register(t1);
#ifdef LAST
RWTexture2D<float4> result : register(u0);
#else
RWTexture2D<float4> featureOut[GROUPS] : register(u0);
#endif

float Luma(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }

// JPEG works in 8x8 blocks on a fixed grid. Knowing where on it a pixel sits
// lets the network tell block edges from real ones.
float Grid(int x) { return cos(6.2831853 * ((x & 7) + 0.5) / 8); }

[numthreads(8, 8, 1)] void CSNet(uint3 id : SV_DispatchThreadID) {
    uint w, h;
    color.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;
    int2 p = int2(id.xy), maxP = int2(w, h) - 1;
    int o, k = 0;
    float4 sum[OUT_GROUPS];
    [unroll] for (o = 0; o < OUT_GROUPS; ++o) sum[o] = bias[o];
    [unroll] for (int tap = 0; tap < 9; ++tap) {
        int2 q = p + int2(tap % 3, tap / 3) - 1;
        int3 c = int3(clamp(q, int2(0, 0), maxP), 0);
#ifdef FIRST
        float x[3] = {Luma(color.Load(c).rgb) - 0.5, Grid(q.x), Grid(q.y)};
        [unroll] for (int i = 0; i < 3; ++i, ++k)
            [unroll] for (o = 0; o < OUT_GROUPS; ++o) sum[o] += x[i] * weight[k * OUT_GROUPS + o];
#else
        [unroll] for (int g = 0; g < GROUPS; ++g, k += 4) {
            float4 x = feature[g].Load(c);
            [unroll] for (o = 0; o < OUT_GROUPS; ++o)
                sum[o] += x.x * weight[k * OUT_GROUPS + o] + x.y * weight[(k + 1) * OUT_GROUPS + o] +
                          x.z * weight[(k + 2) * OUT_GROUPS + o] + x.w * weight[(k + 3) * OUT_GROUPS + o];
        }
#endif
    }

#ifndef LAST
    [unroll] for (o = 0; o < OUT_GROUPS; ++o) featureOut[o][id.xy] = max(sum[o], sum[o] * 0.1);
#else
    // The network only draws brightness. Color comes from the neighbours whose
    // brightness fits best, which also tightens the card's smeared color edges.
    float3 near[9];
    float luma[9];
    [unroll] for (int n = 0; n < 9; ++n) {
        near[n] = color.Load(int3(clamp(p + int2(n % 3, n / 3) - 1, int2(0, 0), maxP), 0)).rgb;
        luma[n] = Luma(near[n]);
    }
    [unroll] for (int s = 0; s < 4; ++s) {
        int2 side = int2(s & 1, s >> 1) * 2 - 1;  // which quarter of the pixel
        int nx = 4 + side.x, ny = 4 + side.y * 3, nd = nx + side.y * 3;
        float y = saturate(0.5625 * luma[4] + 0.1875 * (luma[nx] + luma[ny]) + 0.0625 * luma[nd] + sum[0][s]);
        float3 tint = 0;
        float total = 0;
        [unroll] for (n = 0; n < 9; ++n) {
            float2 d = float2(n % 3, n / 3) - 1 - side * 0.25;
            float fit = exp(-dot(d, d) * 1.2 - abs(luma[n] - y) * 10.0);
            tint += (near[n] - luma[n]) * fit;
            total += fit;
        }
        result[id.xy * 2 + uint2(s & 1, s >> 1)] = float4(saturate(y + tint / max(total, 1e-5)), 1);
    }
#endif
}
