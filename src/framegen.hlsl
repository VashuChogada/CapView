// Frame generation: estimates how everything moved between the last two video
// frames, then draws the picture as it would have looked at any moment between.
// Plain compute shaders (feature level 11.0), so it runs on any GPU vendor.
//
// Once per video frame:  CSLuma + CSDetail (pyramid), CSMoving (skip the HUD)
//                        -> CSFlow, CSMedian, CSAgree per level, both directions
//                        -> CSTrust, CSPull, CSCheck (fill what can't be known)
//                        -> CSCut
// Once per drawn frame:  CSSplat -> CSResolve -> CSMedian -> PSWarp
//
// Motion vectors are in video pixels. "A" is the older frame, "B" the newer.

cbuffer Params : register(b0) {
    float2 videoSize;  // pixels
    float2 gridSize;   // cells in the output of this pass
    float2 lumaSize;   // texels in the luma level(s) being read
    float cell;        // output cell size, in video pixels
    float texel;       // luma texel size, in video pixels
    float phase;       // 0 = frame A, 1 = frame B
    uint flags;
    uint stride;       // how far away CSAgree looks for better motion
    float pad;
};
#define F_COARSEST 1u  // no coarser level to start from: search wide instead
#define F_TEMPORAL 2u  // last pair's motion is available as a hint
#define F_TAPS4 4u     // luma source is 4x larger, not 2x
#define F_WIDE 8u      // search wide where nothing else fits
#define F_FAST 16u     // cheaper final image

// Tuned on game footage with every other frame hidden and compared afterwards.
// Lengths are for 1080p and scale with the picture.
static const float kChangeLow = 0.01, kChangeHigh = 0.04;  // brightness change that counts as movement
static const float kSame = 0.3;        // motion closer than this isn't worth trying twice
static const float kAgreeing = 1.5;    // neighbours this close are in agreement
static const float kLonely = 0.0015;   // cost per pixel of disagreeing with a neighbour...
static const float kLonelyMax = 8.0;   // ...up to this many pixels, so real edges survive
static const float kMismatch = 2.0;    // further apart there and back: hidden in the other frame
static const float kBacking = 3;       // neighbours (of 8) that must share a motion to trust it
static const float kDistinct = 0.02;   // how much better unshared motion must fit to be kept

SamplerState linearClamp : register(s0);

static const int2 kDir8[8] = {int2(1, 0), int2(-1, 0), int2(0, 1),  int2(0, -1),
                              int2(1, 1), int2(-1, -1), int2(1, -1), int2(-1, 1)};

// ---------------------------------------------------------------- luma pyramid

Texture2D<float4> lumaIn : register(t0);  // color frame or finer luma level
RWTexture2D<float> lumaOut : register(u0);

float ReadLuma(float2 uv) {
    float4 c = lumaIn.SampleLevel(linearClamp, uv, 0);
#ifdef FROM_COLOR
    return dot(c.rgb, float3(0.299, 0.587, 0.114));
#else
    return c.r;
#endif
}

[numthreads(8, 8, 1)] void CSLuma(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    float2 uv = (id.xy + 0.5) / gridSize;
    if (flags & F_TAPS4) {
        float2 o = 0.25 / gridSize;
        lumaOut[id.xy] = 0.25 * (ReadLuma(uv + o) + ReadLuma(uv - o) + ReadLuma(uv + float2(o.x, -o.y)) +
                                 ReadLuma(uv + float2(-o.x, o.y)));
    } else {
        lumaOut[id.xy] = ReadLuma(uv);  // on the corner of four texels = 2x2 average
    }
}

// What motion is matched on. x: luma minus most of its local average, which
// ignores overall brightness changes (fades, flashes, moving lights). y: luma.
RWTexture2D<float2> matchOut : register(u0);

[numthreads(8, 8, 1)] void CSDetail(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    float2 uv = (id.xy + 0.5) / gridSize, inv = 1.0 / gridSize;
    float l = lumaIn.Load(int3(id.xy, 0)).r, mean = l;
    // Eight bilinear taps between texels cover the 5x5 surroundings.
    [unroll] for (int i = 0; i < 8; ++i)
        mean += lumaIn.SampleLevel(linearClamp, uv + kDir8[i] * 1.5 * inv, 0).r * (i < 4 ? 2 : 4);
    matchOut[id.xy] = float2(l - 0.7 * mean / 25.0, l);
}

Texture2D<float2> matchSrc : register(t0);
Texture2D<float2> matchDst : register(t1);

// 1 where something changed between the frames, 0 where the picture is
// identical: HUD, menus, text. Those would otherwise drag the motion of
// everything around them toward "not moving". Coarser levels are averaged.
[numthreads(8, 8, 1)] void CSMoving(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    float change = 0;
    [unroll] for (int i = 0; i < 9; ++i) {
        int3 q = int3(clamp(int2(id.xy) + int2(i % 3, i / 3) - 1, int2(0, 0), int2(gridSize) - 1), 0);
        change = max(change, abs(matchSrc.Load(q).y - matchDst.Load(q).y));
    }
    lumaOut[id.xy] = saturate((change - kChangeLow) / (kChangeHigh - kChangeLow));
}

// ---------------------------------------------------------------- motion search
Texture2D<float4> flowCoarse : register(t2);
Texture2D<float4> flowPrev : register(t3);
Texture2D<float> movingMask : register(t4);
RWTexture2D<float4> flowOut : register(u0);

// FINE reads luma at twice the grid resolution, with an even window so that it
// stays centered on the cell.
#ifdef FINE
#define WIN 6
#else
#define WIN 5
#endif
static float gWin[WIN * WIN], gWeight[WIN * WIN];
static float2 gOrigin;  // top-left window texel

float MatchCost(float2 mv) {
    float2 inv = 1.0 / lumaSize, base = (gOrigin + 0.5 + mv / texel) * inv;
    float cost = 0;
    [unroll] for (int i = 0; i < WIN * WIN; ++i)
        cost += gWeight[i] * abs(gWin[i] - matchDst.SampleLevel(linearClamp, base + float2(i % WIN, i / WIN) * inv, 0).x);
    // Leaving the picture means matching against smeared edge pixels.
    float2 c = base + (WIN - 1) * 0.5 * inv;
    return any(c < 0 || c > 1) ? cost + 0.02 : cost;
}

// Loads the window around a spot of the source frame.
void Prepare(int2 p) {
    gOrigin = floor((p + 0.5) * cell / texel - WIN * 0.5 + 0.01);
    int2 maxT = int2(lumaSize) - 1;
    float total = 0;
    int i;
    [unroll] for (i = 0; i < WIN * WIN; ++i) {
        int3 q = int3(clamp(int2(gOrigin) + int2(i % WIN, i / WIN), int2(0, 0), maxT), 0);
        gWin[i] = matchSrc.Load(q).x;
        gWeight[i] = movingMask.Load(q) + 0.02;
        total += gWeight[i];
    }
    [unroll] for (i = 0; i < WIN * WIN; ++i) gWeight[i] /= total;
}

[numthreads(8, 8, 1)] void CSFlow(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    Prepare(id.xy);
    const float smooth = 0.0005 / texel;  // cost per pixel of disagreement with the surroundings
    float2 around = 0;
    int2 p0 = 0, maxC = 0;
#ifdef FINE
    // Same grid as the previous pass: just polish what it found.
    static const int kHints = 5;
    static const int2 kOff[5] = {int2(0, 0), int2(2, 0), int2(-2, 0), int2(0, 2), int2(0, -2)};
    p0 = int2(id.xy);
    maxC = int2(gridSize) - 1;
    around = flowCoarse.Load(int3(id.xy, 0)).xy;
    const int rounds = 4;
#else
    static const int kHints = 8;
    static const int2 kOff[8] = {int2(0, 0),  int2(1, 0), int2(0, 1),  int2(1, 1),
                                 int2(-1, 0), int2(2, 1), int2(1, -1), int2(0, 2)};
    const bool top = (flags & F_COARSEST) != 0;
    if (!top) {
        uint cw, ch;
        flowCoarse.GetDimensions(cw, ch);
        p0 = int2(floor((id.xy + 0.5) * 0.5 - 0.5));
        maxC = int2(cw, ch) - 1;
        around = flowCoarse.SampleLevel(linearClamp, (id.xy + 0.5) * 0.5 / float2(cw, ch), 0).xy;
    }
    const int rounds = 3;
#endif

    // One loop over every candidate, whatever it comes from: MatchCost is big,
    // and inlining it once instead of five times is several times faster.
    float2 best = 0, from = 0;
    float bestCost = 1e9, size = texel;
    const int kWideCount = 121;
    const int wideAt = 2 + kHints, walkAt = wideAt + kWideCount, end = walkAt + rounds * 8;
    int k = 0;
    [loop] while (k < end) {
        float2 mv = 0;
        float bonus = 0;
        if (k == 0) {
            bonus = 0.0004;  // standing still is the best guess when all else is equal
        } else if (k == 1) {
            if (flags & F_TEMPORAL) mv = flowPrev.SampleLevel(linearClamp, (id.xy + 0.5) / gridSize, 0).xy;
        } else if (k < wideAt) {
            mv = flowCoarse.Load(int3(clamp(p0 + kOff[k - 2], int2(0, 0), maxC), 0)).xy;
        } else if (k < walkAt) {
            int n = k - wideAt;
            mv = float2(n % 11 - 5, n / 11 - 5) * texel;
        } else {
            // Walk downhill: two rounds at full step, then shrinking.
            int n = k - walkAt;
            if ((n & 7) == 0) {
                if (n == 8 && all(from == best)) {  // the first round found nothing, nor would the same again
                    k += 8;
                    n += 8;
                }
                from = best;
                if (n >= 16) size *= 0.5;
            }
            mv = from + kDir8[n & 7] * size;
        }
        [branch] if (k == 0 || any(abs(mv - best) > kSame)) {  // neighbours often suggest the same thing
            float c = MatchCost(mv) + length(mv - around) * smooth - bonus;
            if (c < bestCost) { bestCost = c; best = mv; }
        }
        ++k;
#ifdef FINE
        if (k == wideAt) k = walkAt;
#else
        if (k == 2 && top) k = wideAt;
        // Nothing fits: probably something small and fast that the coarser
        // levels couldn't see. Worth a wide search, but only then.
        if (k == wideAt && !top && !((flags & F_WIDE) && bestCost > 0.025)) k = walkAt;
#endif
    }
    flowOut[id.xy] = float4(best, bestCost, 0);
}

// Consensus: lets every spot adopt a neighbour's motion if it fits about as
// well and agrees better with everyone around. Without this, areas with vague
// texture (roads, sky, blurred ground) crumble into blocks that each go their
// own way. The penalty is capped, so real object edges stay sharp.
[numthreads(8, 8, 1)] void CSAgree(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    int2 p = int2(id.xy), maxC = int2(gridSize) - 1;
    int i, k;
    const float unit = videoSize.y / 1080;  // thresholds are meant for 1080p
    float4 own = flowCoarse.Load(int3(p, 0));
    float2 around[8];
    float apart = 0;
    [unroll] for (i = 0; i < 8; ++i) {
        around[i] = flowCoarse.Load(int3(clamp(p + kDir8[i], int2(0, 0), maxC), 0)).xy;
        apart = max(apart, length(around[i] - own.xy));
    }
    [branch] if (apart < kAgreeing * unit && own.z < 0.02) {  // already in agreement: most of the picture
        flowOut[id.xy] = own;
        return;
    }
    Prepare(p);
    float2 best = 0;
    float bestCost = 1e9, bestMatch = 0;
    [loop] for (k = 0; k < 17; ++k) {
        int2 off = k == 0 ? int2(0, 0) : kDir8[(k - 1) & 7] * int(stride);
        float2 mv = flowCoarse.Load(int3(clamp(p + off, int2(0, 0), maxC), 0)).xy;
        // Or continue the trend there: ground moves faster and faster toward
        // the camera, so the right motion here may not exist anywhere yet.
        if (k > 8) {
            int2 far = p + off * 2;
            if (any(far < 0 || far > maxC)) continue;
            mv = mv * 2 - flowCoarse.Load(int3(far, 0)).xy;
        }
        if (k > 0 && all(abs(mv - best) < 0.25 * unit)) continue;
        float match = MatchCost(mv), lonely = 0;
        [unroll] for (i = 0; i < 8; ++i) lonely += min(length(mv - around[i]) / unit, kLonelyMax);
        float c = match + lonely * kLonely;
        if (c < bestCost) { bestCost = c; bestMatch = match; best = mv; }
    }
    flowOut[id.xy] = float4(best, bestMatch, 0);
}

// Vector median: throws out stray vectors without blurring motion edges.
[numthreads(8, 8, 1)] void CSMedian(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    float4 v[9];
    int i, j;
    int2 maxC = int2(gridSize) - 1;
    [unroll] for (i = 0; i < 9; ++i)
        v[i] = flowCoarse.Load(int3(clamp(int2(id.xy) + int2(i % 3, i / 3) - 1, int2(0, 0), maxC), 0));
    float bestSum = 1e9;
    float4 best = v[4];
    [unroll] for (i = 0; i < 9; ++i) {
        float sum = i == 4 ? -0.5 : 0;  // keep the original on a near tie
        [unroll] for (j = 0; j < 9; ++j) sum += min(length(v[i].xy - v[j].xy), 64.0) 
#ifdef MID
            * (0.1 + max(v[j].z, v[j].w));  // visibility in either frame
#else
            / (1.0 + 40.0 * v[j].z);  // match cost
#endif
        if (sum < bestSum) { bestSum = sum; best = v[i]; }
    }
    flowOut[id.xy] = best;
}

// ---------------------------------------------------------------- occlusion

Texture2D<float4> flowFwd : register(t2);   // from the frame being processed
Texture2D<float4> flowBack : register(t3);  // from the other frame

float Mismatch(int2 p) {
    float2 mv = flowFwd.Load(int3(p, 0)).xy;
    float2 uv = ((p + 0.5) * cell + mv) / videoSize;
    if (any(uv < 0 || uv > 1)) return 100;
    float2 back = flowBack.SampleLevel(linearClamp, uv, 0).xy;
    return length(mv + back) / (videoSize.y / 1080 + 0.04 * length(mv));
}

// Keeps only motion that can be trusted: the same there and back, and shared by
// most of the surroundings. Blurry ground and flat areas are full of lucky
// matches that pass the first test alone. w = 1 where trusted (xy scaled by it).
[numthreads(8, 8, 1)] void CSTrust(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    int2 p = int2(id.xy), maxC = int2(gridSize) - 1;
    float2 mv = flowFwd.Load(int3(p, 0)).xy;
    float tol = 1.5 * videoSize.y / 1080 + 0.12 * length(mv), backing = 0;
    [unroll] for (int i = 0; i < 8; ++i)
        backing += length(flowFwd.Load(int3(clamp(p + kDir8[i] * 2, int2(0, 0), maxC), 0)).xy - mv) < tol;
    flowOut[p] = Mismatch(p) < kMismatch && backing >= kBacking ? float4(mv, 0, 1) : 0;
}

// Averages trusted motion into ever coarser levels, to fill large holes from.
[numthreads(8, 8, 1)] void CSPull(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    flowOut[id.xy] = flowFwd.SampleLevel(linearClamp, (id.xy + 0.5) / gridSize, 0);
}

Texture2D<float4> trusted[5] : register(t5);  // [0] at grid size, then halving

// Replaces untrusted motion: from a similar-looking trusted spot nearby, else a
// smooth blend of the wider area. Moving together a little wrong looks far
// better than tearing. w = 1 where the spot is hidden in the other frame.
[numthreads(8, 8, 1)] void CSCheck(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    int2 p = int2(id.xy), maxC = int2(gridSize) - 1;
    float4 f = flowFwd.Load(int3(p, 0));
    if (trusted[0].Load(int3(p, 0)).w > 0.5) {
        flowOut[p] = float4(f.xyz, 0);
        return;
    }
    static const int kRing[5] = {1, 2, 3, 5, 8};
    float2 uv = (p + 0.5) / gridSize, fill = f.xy;
    float own = matchSrc.SampleLevel(linearClamp, uv, 0).y, bestW = 0;
    int i;
    [loop] for (int r = 0; r < 5; ++r) {
        [loop] for (i = 0; i < 8; ++i) {
            int2 q = p + kDir8[i] * kRing[r];
            if (any(q < 0 || q > maxC)) continue;
            float4 t = trusted[0].Load(int3(q, 0));
            if (t.w < 0.5) continue;
            float w = exp(-abs(matchSrc.SampleLevel(linearClamp, (q + 0.5) / gridSize, 0).y - own) * 4.0) / (kRing[r] + 1.0);
            if (w > bestW) { bestW = w; fill = t.xy; }
        }
    }
    if (bestW == 0) {
        float left = 1;
        float2 sum = 0;
        [unroll] for (i = 1; i < 5; ++i) {
            float4 t = trusted[i].SampleLevel(linearClamp, uv, 0);
            float w = left * saturate(t.w * 6.0);
            sum += t.xy / max(t.w, 1e-4) * w;
            left -= w;
        }
        if (left < 0.9) fill = sum / (1 - left);
    }
    bool hidden = Mismatch(p) >= kMismatch;
    if (!hidden) {  // matches fine, just has no backing: keep it if it's clearly something of its own
        Prepare(p);
        if (MatchCost(fill) > MatchCost(f.xy) + kDistinct) fill = f.xy;
    }
    flowOut[p] = float4(fill, f.z, hidden);
}

// Totals for the whole picture, to recognise cuts between scenes.
RWByteAddressBuffer statsOut : register(u0);

[numthreads(8, 8, 1)] void CSCut(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    float4 f = flowFwd.Load(int3(id.xy, 0));
    statsOut.InterlockedAdd(0, uint(saturate(f.z * 4.0) * 255.0));
    statsOut.InterlockedAdd(4, uint(f.w * 255.0));
    statsOut.InterlockedAdd(8, 255u);
}

// ---------------------------------------------------------------- per drawn frame

Texture2D<float4> flowAB : register(t2);
Texture2D<float4> flowBA : register(t3);
RWTexture2D<uint> splatA : register(u1);
RWTexture2D<uint> splatB : register(u2);

uint Pack(float4 f, uint2 p) {
    // Trustworthy and well matched wins; fast things are usually in front.
    float score = (f.w > 0.5 ? 0.0 : 0.5) + 0.3 * saturate(1.0 - f.z * 12.0) + 0.2 * saturate(length(f.xy) / 64.0);
    return (uint(1.0 + score * 4094.0) << 20) | (p.y * uint(gridSize.x) + p.x);
}

// Throw every motion vector to where it is at this moment.
[numthreads(8, 8, 1)] void CSSplat(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    float4 a = flowAB.Load(int3(id.xy, 0)), b = flowBA.Load(int3(id.xy, 0));
    int2 pa = int2(floor(id.xy + 0.5 + a.xy * phase / cell));
    int2 pb = int2(floor(id.xy + 0.5 + b.xy * (1 - phase) / cell));
    int2 size = int2(gridSize);
    if (all(pa >= 0 && pa < size)) InterlockedMax(splatA[pa], Pack(a, id.xy));
    if (all(pb >= 0 && pb < size)) InterlockedMax(splatB[pb], Pack(b, id.xy));
}

Texture2D<uint> splatInA : register(t4);
Texture2D<uint> splatInB : register(t5);

static float2 gBest, gVis;
static float gBestCost;

// Could this motion pass through this spot? Keeps the most convincing one.
void Consider(float2 center, float2 mv) {
    float2 ua = (center - mv * phase) / videoSize, ub = (center + mv * (1 - phase)) / videoSize;
    float4 fa = flowAB.SampleLevel(linearClamp, ua, 0), fb = flowBA.SampleLevel(linearClamp, ub, 0);
    float tol = 1.5 * videoSize.y / 1080 + 0.06 * length(mv);
    float va = all(ua >= 0 && ua <= 1) ? saturate(2.0 - length(fa.xy - mv) / tol) : 0;
    float vb = all(ub >= 0 && ub <= 1) ? saturate(2.0 - length(fb.xy + mv) / tol) : 0;

    float2 inv = 1.0 / lumaSize;
    float diff = 0;
    [unroll] for (int y = -1; y <= 1; ++y)
        [unroll] for (int x = -1; x <= 1; ++x) {
            float2 o = float2(x, y) * 1.5 * inv;
            diff += abs(matchSrc.SampleLevel(linearClamp, ua + o, 0).x - matchDst.SampleLevel(linearClamp, ub + o, 0).x);
        }
    diff /= 9.0;
    // Seen in both frames: they must agree. Seen in one: plausible only if that
    // frame knows this spot gets hidden. Seen in neither: last resort.
    float both = min(va, vb), one = max(va * fa.w, vb * fb.w);
    float cost = lerp(lerp(0.30 + diff, 0.10, one), diff, both);
    if (cost < gBestCost) {
        gBestCost = cost;
        gBest = mv;
        gVis = float2(va, vb);
    }
}

// xy = motion through this spot, z = how visible it is in A, w = in B.
[numthreads(8, 8, 1)] void CSResolve(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    float2 center = (id.xy + 0.5) * cell;
    int2 maxC = int2(gridSize) - 1;
    uint w = uint(gridSize.x);
    gBestCost = 1e9;
    gBest = 0;
    gVis = 0;
    Consider(center, 0);
    [loop] for (int i = 0; i < 9; ++i) {
        int3 q = int3(clamp(int2(id.xy) + int2(i % 3, i / 3) - 1, int2(0, 0), maxC), 0);
        uint a = splatInA.Load(q), b = splatInB.Load(q), ia = a & 0xfffff, ib = b & 0xfffff;
        if (a) Consider(center, flowAB.Load(int3(ia % w, ia / w, 0)).xy);
        if (b) Consider(center, -flowBA.Load(int3(ib % w, ib / w, 0)).xy);
    }
    flowOut[id.xy] = float4(gBest, gVis);
}

// ---------------------------------------------------------------- final image

Texture2D<float4> colorA : register(t0);
Texture2D<float4> colorB : register(t1);
Texture2D<float4> flowMid : register(t2);
ByteAddressBuffer stats : register(t3);

struct VSOut { float4 pos : SV_Position; };

VSOut VSFull(uint id : SV_VertexID) {
    VSOut o;
    o.pos = float4(float2((id << 1) & 2, id & 2) * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}

// Catmull-Rom in five bilinear taps: keeps generated frames as crisp as real
// ones, so the two don't visibly alternate.
float3 Crisp(Texture2D<float4> t, float2 p) {
    float2 c = floor(p - 0.5) + 0.5, f = p - c;
    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2, inv = 1.0 / videoSize;
    float2 p0 = (c - 1) * inv, p12 = (c + w2 / w12) * inv, p3 = (c + 2) * inv;
    float4 s = float4(t.SampleLevel(linearClamp, p12, 0).rgb, 1) * w12.x * w12.y;
    s += float4(t.SampleLevel(linearClamp, float2(p12.x, p0.y), 0).rgb, 1) * w12.x * w0.y;
    s += float4(t.SampleLevel(linearClamp, float2(p0.x, p12.y), 0).rgb, 1) * w0.x * w12.y;
    s += float4(t.SampleLevel(linearClamp, float2(p3.x, p12.y), 0).rgb, 1) * w3.x * w12.y;
    s += float4(t.SampleLevel(linearClamp, float2(p12.x, p3.y), 0).rgb, 1) * w12.x * w3.y;
    return saturate(s.rgb / s.a);
}

float3 Mix(float3 a, float3 b, float2 vis) {
    // Both visible: cross-fade. Otherwise lean on the frame that can see it.
    float wa = (1 - phase) * (vis.x + 0.02), wb = phase * (vis.y + 0.02);
    return (a * wa + b * wb) / (wa + wb);
}

float4 PSWarp(VSOut i) : SV_Target {
    float2 p = i.pos.xy;
    int3 ip = int3(p, 0);
    // A cut between scenes: nothing sensible lies in between, so don't invent it.
    float n = max(1.0, float(stats.Load(8)));
    if (stats.Load(4) / n > 0.65 && stats.Load(0) / n > 0.03) return float4(colorA.Load(ip).rgb, 1);

    float2 g = p / cell - 0.5, f = frac(g);
    int2 g0 = int2(floor(g)), maxC = int2(gridSize) - 1;
    float4 m[4];
    float2 lo = 1e9, hi = -1e9;
    int k;
    [unroll] for (k = 0; k < 4; ++k) {
        m[k] = flowMid.Load(int3(clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), maxC), 0));
        lo = min(lo, m[k].xy);
        hi = max(hi, m[k].xy);
    }
    float w[4] = {(1 - f.x) * (1 - f.y), f.x * (1 - f.y), (1 - f.x) * f.y, f.x * f.y};

    float3 color;
    [branch] if (all(hi - lo < 1.5 * videoSize.y / 1080)) {
        // Everything around here moves together.
        float4 mv = m[0] * w[0] + m[1] * w[1] + m[2] * w[2] + m[3] * w[3];
        float2 pa = p - mv.xy * phase, pb = p + mv.xy * (1 - phase);
        float3 a, b;
        [branch] if (flags & F_FAST) {
            a = colorA.SampleLevel(linearClamp, pa / videoSize, 0).rgb;
            b = colorB.SampleLevel(linearClamp, pb / videoSize, 0).rgb;
        } else {
            a = Crisp(colorA, pa);
            b = Crisp(colorB, pb);
        }
        color = Mix(a, b, mv.zw);
    } else {
        // A motion edge runs through: let each neighbour vote, trusting the ones
        // whose two frames agree on this exact pixel.
        float3 sum = 0;
        float total = 1e-5;
        [unroll] for (k = 0; k < 4; ++k) {
            float3 a = colorA.SampleLevel(linearClamp, (p - m[k].xy * phase) / videoSize, 0).rgb;
            float3 b = colorB.SampleLevel(linearClamp, (p + m[k].xy * (1 - phase)) / videoSize, 0).rgb;
            float d = dot(abs(a - b), 1.0 / 3), both = min(m[k].z, m[k].w);
            float weight = (w[k] + 0.02) * exp(-d * both * 6.0) * (max(m[k].z, m[k].w) + 0.02);
            sum += Mix(a, b, m[k].zw) * weight;
            total += weight;
        }
        color = sum / total;
    }

    // HUD, text, crosshairs: a detailed pixel that is identical in both frames
    // isn't moving, whatever happens behind it.
    float3 sa = colorA.Load(ip).rgb, sb = colorB.Load(ip).rgb;
    float still = saturate(1.5 - dot(abs(sa - sb), 1.0 / 3) * 96.0);
    [branch] if (still > 0) {
        int2 maxP = int2(videoSize) - 1;
        float detail = 0, change = 0;
        [unroll] for (k = 0; k < 4; ++k) {
            int3 q = int3(clamp(ip.xy + kDir8[k], int2(0, 0), maxP), 0);
            float3 na = colorA.Load(q).rgb, nb = colorB.Load(q).rgb;
            detail = max(detail, dot(abs(na - sa), 1.0 / 3));
            change += dot(abs(na - nb), 1.0 / 3);
        }
        color = lerp(color, sa, still * saturate(detail * 12.0 - 0.3) * saturate(1.5 - change * 8.0));
    }
    return float4(color, 1);
}
