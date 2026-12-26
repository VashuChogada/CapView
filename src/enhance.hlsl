// "Enhanced" scaling: enlarges along edges instead of across them, so diagonals
// stay smooth where plain bicubic shows stairs, then sharpens without halos.

cbuffer Params : register(b0) {
    // Same layout as the renderer's shaders.
    float4 range;  // x: sharpness, 0..1
    float4 coef;   // xy: source pixels per output pixel
    float4 size;   // zw: source width/height
};
Texture2D tex0 : register(t0);
SamplerState samp0 : register(s0);

struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };

float Luma(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }

float4 PSUpscale(VSOut i) : SV_Target {
    float2 p = i.uv * size.zw - 0.5, f = frac(p);
    int2 base = int2(floor(p)), maxPos = int2(size.zw) - 1;
    float3 c[16];
    float l[16];
    int k;
    [unroll] for (k = 0; k < 16; ++k) {
        c[k] = tex0.Load(int3(clamp(base + int2(k % 4, k / 4) - 1, int2(0, 0), maxPos), 0)).rgb;
        l[k] = Luma(c[k]);
    }

    // Which way does the edge run here? Structure tensor of the inner 2x2.
    float bw[4] = {(1 - f.x) * (1 - f.y), f.x * (1 - f.y), (1 - f.x) * f.y, f.x * f.y};
    float xx = 1e-5, yy = 1e-5, xy = 0;
    [unroll] for (k = 0; k < 4; ++k) {
        int n = 5 + (k & 1) + (k >> 1) * 4;
        float gx = l[n + 1] - l[n - 1], gy = l[n + 4] - l[n - 4];
        xx += gx * gx * bw[k];
        yy += gy * gy * bw[k];
        xy += gx * gy * bw[k];
    }
    float d = sqrt((xx - yy) * (xx - yy) + 4 * xy * xy);
    float aniso = d / (xx + yy);  // 0 = no clear direction, 1 = a clean edge
    float2 across = normalize(float2(xx - yy + d, 2 * xy) + float2(1e-6, 0));
    if (yy > xx) across = normalize(float2(2 * xy, yy - xx + d) + float2(0, 1e-6));
    aniso *= saturate(sqrt(xx + yy) * 12);

    // Lanczos-like kernel, stretched along the edge and tightened across it.
    float2 along = float2(-across.y, across.x);
    float sAcross = 1.0 + 0.12 * aniso, sAlong = 1.0 - 0.42 * aniso;
    float3 sum = 0;
    float total = 0;
    [unroll] for (k = 0; k < 16; ++k) {
        float2 o = float2(k % 4, k / 4) - 1 - f;
        float2 r = float2(dot(o, across) * sAcross, dot(o, along) * sAlong);
        float d2 = min(dot(r, r), 4.0);
        // Polynomial stand-in for lanczos2: no trigonometry, zero at radius 2.
        float a = 0.4 * d2 - 1.0, b = 0.25 * d2 - 1.0;
        float w = (25.0 / 16.0 * a * a - 9.0 / 16.0) * b * b;
        sum += c[k] * w;
        total += w;
    }
    // Never brighter or darker than the pixels around it: no ringing.
    float3 lo = min(min(c[5], c[6]), min(c[9], c[10])), hi = max(max(c[5], c[6]), max(c[9], c[10]));
    return float4(clamp(sum / total, lo, hi), 1);
}

// Shrinks by up to 2x, weighing each source pixel by how much of it lands in
// the output pixel. For fitting the neural network's doubled picture.
float4 PSShrink(VSOut i) : SV_Target {
    float2 center = i.uv * size.zw, lo = center - coef.xy * 0.5, hi = center + coef.xy * 0.5;
    int2 base = int2(floor(lo)), maxPos = int2(size.zw) - 1;
    float3 sum = 0;
    float total = 0;
    [unroll] for (int y = 0; y < 3; ++y)
        [unroll] for (int x = 0; x < 3; ++x) {
            float2 p = base + int2(x, y), cover = saturate(min(hi, p + 1) - max(lo, p));
            sum += tex0.Load(int3(clamp(base + int2(x, y), int2(0, 0), maxPos), 0)).rgb * (cover.x * cover.y);
            total += cover.x * cover.y;
        }
    return float4(sum / total, 1);
}

// Sharpens as far as each pixel's surroundings allow without clipping, and
// backs off in noisy or already harsh spots.
float4 PSSharpen(VSOut i) : SV_Target {
    int3 p = int3(i.uv * size.zw, 0);
    int2 maxPos = int2(size.zw) - 1;
    float3 m = tex0.Load(p).rgb;
    float3 n = tex0.Load(int3(p.x, max(p.y - 1, 0), 0)).rgb, s = tex0.Load(int3(p.x, min(p.y + 1, maxPos.y), 0)).rgb;
    float3 w = tex0.Load(int3(max(p.x - 1, 0), p.y, 0)).rgb, e = tex0.Load(int3(min(p.x + 1, maxPos.x), p.y, 0)).rgb;
    float3 lo = min(min(n, s), min(w, e)), hi = max(max(n, s), max(w, e));
    // Largest negative lobe that keeps the result between 0 and 1.
    float3 a = min(lo, m) / (4 * max(hi, 1e-3)), b = (1 - max(hi, m)) / (4 * min(lo, 0.999) - 4);
    float lobe = max(-0.1875, min(max(max(max(-a.r, b.r), max(-a.g, b.g)), max(-a.b, b.b)), 0));
    float ln = Luma(n), ls = Luma(s), lw = Luma(w), le = Luma(e), lm = Luma(m);
    float span = max(max(max(ln, ls), max(lw, le)), lm) - min(min(min(ln, ls), min(lw, le)), lm);
    float noise = saturate(abs((ln + ls + lw + le) * 0.25 - lm) / max(span, 1e-3));
    lobe *= range.x * (1 - 0.5 * noise) * saturate(span * 24);  // leave flat areas (and compression noise) alone
    return float4(saturate((m + (n + s + w + e) * lobe) / (1 + 4 * lobe)), 1);
}
