// Frame generation: estimates how everything moved between the last two video
// frames, then draws the picture as it would have looked at any moment between.
// Plain compute shaders (feature level 11.0), so it runs on any GPU vendor.
//
// Once per video frame:  CSLuma + CSDetail (pyramid), CSMoving (skip the HUD)
//                        -> CSFlow, CSMedian, CSAgree per level, both directions
//                        -> CSTrust, CSPull (what is certain)
//                        -> CSPick, CSGuess, CSPlane (how the ground moves)
//                        -> CSCheck (fill what can't be known)
//                        -> CSCut
// Once per drawn frame:  CSSplat -> CSResolve -> CSMedian -> PSWarp (both frames,
//                        moved to this moment) -> CSLook, CSLean (a small network:
//                        which of the two to believe where) -> PSBlend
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
    float tintLevel;   // mip of the tints with one texel per output cell
};
#define F_COARSEST 1u  // no coarser level to start from: search wide instead
#define F_TEMPORAL 2u  // last pair's motion is available as a hint
#define F_TAPS4 4u     // luma source is 4x larger, not 2x
#define F_WIDE 8u      // search wide where nothing else fits
#define F_FAST 16u     // cheaper final image
#define F_BACK 32u     // working from frame B to frame A
#define F_MENU 64u     // the layers of a menu are there

// Tuned on game footage with every other frame hidden and compared afterwards.
// Lengths are for 1080p and scale with the picture.
static const float kChangeLow = 0.01, kChangeHigh = 0.04;  // brightness change that counts as movement
static const float kTint = 0.15, kTintMax = 0.4;  // cost of matching something of another color
static const float kUnlikeTint = 1;    // and how much color says about what belongs together, next to brightness
static const float kSame = 0.3;        // motion closer than this isn't worth trying twice
static const float kAgreeing = 1.5;    // neighbours this close are in agreement
static const float kLonely = 0.001;    // cost per pixel of disagreeing with a neighbour...
static const float kLonelyMax = 8.0;   // ...up to this many pixels, so real edges survive
static const float kMismatch = 2.0;    // further apart there and back: hidden in the other frame
static const float kBacking = 3;       // neighbours (of 8) that must share a motion to trust it
static const float kGround = 0.02;     // how much worse the ground's motion may fit than a lucky find...
static const float kLikely = 0.05;     // ...in an area that mostly is ground...
static const float kLikelyTrusted = 0.03;  // ...and there, than a motion that seemed certain
static const float kGroundShare = 0.3;  // part of an area the ground must fit for that
static const float kStill = 0.004;      // a match this good without moving: it just stands still
static const float kShade = 0.04;       // brightness the ground may change by on its way
static const float kCoverShade = 0.15;  // brightness difference that shows something lies over the ground
static const float kCalm = 0.12;        // at most this much of the picture moves...
static const float kUnsure = 0.6;       // ...and this much of that can't be followed: don't try
static const float kOverlay = 0.55;     // how sure to be that something is laid over the picture
static const float kBroke = 1, kHolds = 0.5;  // marks in the overlay map: just moved; stays put and has detail
static const float kBrokenShare = 0.5;  // moved compared to held, for what's between not to be an overlay either
static const float kLasting = 9;        // frames after which an overlay is one for good, until it changes itself
static const float2 kDiffer = float2(0.04, 0.1);   // when the frames show different things: from, surely
static const float kBehind = 0.06, kInFront = 16;  // cost of drawing what's behind, and how differently things in front move
static const float kDistinct = 0.02;   // how much better unshared motion must fit to be kept
static const float kAstray = 1.5;      // replaced at once: this much more can't be followed than can...
static const float kAstrayShare = 0.15;  // ...and it's at least this part of the area
static const float kNoMatch = 0.03;    // a match this bad: it isn't there in the other frame
static const float kMenuStill = 0.25;  // a menu: at least this much of the picture stands perfectly still...
static const float kSlides = 0.7;      // ...and this much of what moves goes one way, straight...
static const float kReplaced = 0.45;   // ...or this much of what changes can't be followed
static const float2 kHoldsUp = float2(0.35, 0.66);  // part of the block that must be seen sliding, when it goes on
                                                    // calmly and when it leaps; else it's shown as it is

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

// Color without brightness, for telling things apart that are equally bright: a
// pink helmet and the grey road behind it. One texel per cell of the finest
// motion grid, with mips for the coarser ones.
RWTexture2D<float2> tintOut : register(u0);
Texture2D<float2> tintSrc : register(t14);
Texture2D<float2> tintDst : register(t15);

[numthreads(8, 8, 1)] void CSTint(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    float2 uv = (id.xy + 0.5) / gridSize, o = 0.25 / gridSize;
    float3 c = 0.25 * (lumaIn.SampleLevel(linearClamp, uv + o, 0).rgb + lumaIn.SampleLevel(linearClamp, uv - o, 0).rgb +
                       lumaIn.SampleLevel(linearClamp, uv + float2(o.x, -o.y), 0).rgb +
                       lumaIn.SampleLevel(linearClamp, uv + float2(-o.x, o.y), 0).rgb);
    float y = dot(c, float3(0.299, 0.587, 0.114));
    tintOut[id.xy] = float2(c.b - y, c.r - y);
}

// How much the color differs between a spot and where this motion takes it.
float TintChange(float2 tint, float2 to) {
    float2 d = abs(tint - tintDst.SampleLevel(linearClamp, to / videoSize, tintLevel));
    return min(d.x + d.y, kTintMax);
}

// 1 where something changed between the frames, 0 where the picture is
// identical: HUD, menus, text. Those would otherwise drag the motion of
// everything around them toward "not moving". Coarser levels are averaged.
Texture2D<float4> overlayOld : register(t2);
Texture2D<float> movedBefore : register(t4);  // the last pair's CSMoving, averaged over 64 pixels
RWTexture2D<float4> overlayOut : register(u1);

// A picture laid over the game (HUD, menu, text) stays in place for many frames
// while what's behind it moves. Compression stirs up its edges a little, so
// changes only count in proportion to the detail around.
// x: how long it stayed put, y: how surely that's an overlay. An empty sky or a
// plain box stands still as well, so it takes detail, or something moving right
// beside it for a while (z), or a neighbour that is one.
float4 Overlay(int2 p) {
    float lo = 1, hi = 0, stillLo = 1, stillHi = 0, beside = -0.05, spread = 0;
    [unroll] for (int i = 0; i < 9; ++i) {
        int3 q = int3(clamp(p + 2 * (int2(i % 3, i / 3) - 1), int2(0, 0), int2(gridSize) - 1), 0);
        float y = matchDst.Load(q).y;
        lo = min(lo, y);
        hi = max(hi, y);
        float moved = abs(matchSrc.Load(q).y - y);
        if (moved < 0.02) {
            stillLo = min(stillLo, y);
            stillHi = max(stillHi, y);
            spread = max(spread, overlayOld.Load(q).y);
        }
        if (moved > 0.04) beside = 0.06;
    }
    float change = abs(matchSrc.Load(int3(p, 0)).y - matchDst.Load(int3(p, 0)).y);
    if (!(flags & F_TEMPORAL)) return 0;
    float4 old = overlayOld.Load(int3(p, 0));
    if (change > 0.005 + 0.2 * (hi - lo)) return float4(0, 0, 0, old.y >= kOverlay ? kBroke : 0);
    // Standing still proves nothing in a still picture: a menu about to scroll
    // isn't an overlay. Only counts while other things move around here.
    bool busy = movedBefore.SampleLevel(linearClamp, (p + 0.5) / gridSize, 0) > 0.15;
    float age = min(1, old.x + busy / kLasting), sure = min(1, age * kLasting / 4), edge = saturate(old.z + beside * busy);
    bool detail = stillHi - stillLo > 0.1;
    return float4(age, detail || edge > 0.6 || spread > 0.9 ? sure : 0, edge, detail && sure >= kOverlay ? kHolds : 0);
}

// Something that merely stood still for a while, like the player with the world
// rushing by, looks like an overlay too, until it moves. Its outline shows that
// at once, but the flat parts inside look the same as before and would stay
// behind. So those go by the outlines around them, unless they have been there
// for longer: hearts stay, whatever passes behind them.
// Per block of 16x16. x: how much of an overlay just moved, y: how much held.
RWTexture2D<float2> brokenOut : register(u0);

[numthreads(8, 8, 1)] void CSBroken(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    float2 sum = 0;
    [loop] for (int i = 0; i < 256; ++i) {
        float w = overlayOld.Load(int3(id.xy * 16 + int2(i & 15, i >> 4), 0)).w;
        sum += float2(w > 0.75, abs(w - kHolds) < 0.25);
    }
    brokenOut[id.xy] = sum / 256;
}

Texture2D<float2> broken : register(t3);

[numthreads(8, 8, 1)] void CSSettle(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    float4 o = overlayOld.Load(int3(id.xy, 0));
    [branch] if (o.y > 0 && o.w < 0.25 && o.x < 0.98) {
        uint w, h;
        broken.GetDimensions(w, h);
        float2 sum = 0;
        [unroll] for (int i = 0; i < 9; ++i)
            sum += broken.SampleLevel(linearClamp, ((id.xy + 0.5) / 16 + int2(i % 3, i / 3) - 1) / float2(w, h), 0);
        if (sum.x > 0.02 && sum.x > sum.y * kBrokenShare) o = 0;
    }
    overlayOut[id.xy] = o;
}

// For drawing. x: the overlay itself, y: what it hides in a frame, with a margin
// for what compression smeared past its outline and a soft edge.
[numthreads(8, 8, 1)] void CSCover(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    float2 uv = (id.xy + 0.5) / gridSize;
    float around = 0;
    [unroll] for (int i = 0; i < 25; ++i)
        around += overlayOld.SampleLevel(linearClamp, uv + (int2(i % 5, i / 5) - 2) * 2 / gridSize, 0).y > kOverlay;
    float self = smoothstep(0.3, 0.6, overlayOld.Load(int3(id.xy, 0)).y);
    overlayOut[id.xy] = float4(self, max(self, saturate(around * 8 / 25)), 0, 0);
}

[numthreads(8, 8, 1)] void CSMoving(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    float4 overlay = Overlay(id.xy);
    overlayOut[id.xy] = overlay;
    float change = 0;
    [unroll] for (int i = 0; i < 9; ++i) {
        int3 q = int3(clamp(int2(id.xy) + int2(i % 3, i / 3) - 1, int2(0, 0), int2(gridSize) - 1), 0);
        change = max(change, abs(matchSrc.Load(q).y - matchDst.Load(q).y));
    }
    lumaOut[id.xy] = saturate((change - kChangeLow) / (kChangeHigh - kChangeLow)) * (overlay.y < kOverlay);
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
// Every other texel, like the black squares of a chessboard: half the work, and
// it finds the same.
#define TAPS ((WIN * WIN + 1) / 2)
int2 Tap(int i) {
    int n = i * 2;
    if (WIN % 2 == 0) n += (n / WIN) & 1;
    return int2(n % WIN, n / WIN);
}
static float gWin[TAPS], gWeight[TAPS];
static float2 gOrigin;  // top-left window texel
static float2 gSpot, gTint;  // middle of the window in video pixels, and its color

float MatchCost(float2 mv) {
    float2 inv = 1.0 / lumaSize, base = (gOrigin + 0.5 + mv / texel) * inv;
    float cost = 0;
    [unroll] for (int i = 0; i < TAPS; ++i)
        cost += gWeight[i] * abs(gWin[i] - matchDst.SampleLevel(linearClamp, base + Tap(i) * inv, 0).x);
    // Leaving the picture means matching against smeared edge pixels.
    float2 c = base + (WIN - 1) * 0.5 * inv;
    cost += kTint * TintChange(gTint, gSpot + mv);
    return any(c < 0 || c > 1) ? cost + 0.02 : cost;
}

// Loads the window around a spot of the source frame.
void Prepare(int2 p) {
    gOrigin = floor((p + 0.5) * cell / texel - WIN * 0.5 + 0.01);
    gSpot = (p + 0.5) * cell;
    gTint = tintSrc.SampleLevel(linearClamp, gSpot / videoSize, tintLevel);
    int2 maxT = int2(lumaSize) - 1;
    float total = 0;
    int i;
    [unroll] for (i = 0; i < TAPS; ++i) {
        int3 q = int3(clamp(int2(gOrigin) + Tap(i), int2(0, 0), maxT), 0);
        gWin[i] = matchSrc.Load(q).x;
        gWeight[i] = movingMask.Load(q) + 0.02;
        total += gWeight[i];
    }
    [unroll] for (i = 0; i < TAPS; ++i) gWeight[i] /= total;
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
    const int rounds = 3;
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
    [branch] if (apart < kAgreeing * unit && own.z < 0.04) {  // already in agreement: most of the picture
        flowOut[id.xy] = own;
        return;
    }
    Prepare(p);
    float2 best = 0;
    float bestCost = 1e9, bestMatch = 0;
    [loop] for (k = 0; k < 17; ++k) {
        if (k > 12 && stride == 1) break;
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

Texture2D<float4> flowPast : register(t5);  // what CSCheck made of the last pair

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
// z, for Replaced: what changed without a motion to trust counts for a spot being
// replaced at once (unless it was moving already), what can be followed against.
[numthreads(8, 8, 1)] void CSTrust(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    int2 p = int2(id.xy), maxC = int2(gridSize) - 1;
    float2 mv = flowFwd.Load(int3(p, 0)).xy;
    float tol = 1.5 * videoSize.y / 1080 + 0.12 * length(mv), backing = 0;
    [unroll] for (int i = 0; i < 8; ++i)
        backing += length(flowFwd.Load(int3(clamp(p + kDir8[i] * 2, int2(0, 0), maxC), 0)).xy - mv) < tol;
    // Right at the edge a match may just be the smeared border.
    const float unit = videoSize.y / 1080;
    const float2 to = (p + 0.5) * cell + mv, room = min(to, videoSize - to);
    const bool atEdge = min(room.x, room.y) < 8 * unit && length(mv) > 3 * unit;
    const bool known = Mismatch(p) < kMismatch && backing >= kBacking && !atEdge;
    const bool changes = movingMask.SampleLevel(linearClamp, (p + 0.5) / gridSize, 0) > 0.3;
    const float4 last = flowPast.Load(int3(p, 0));
    const bool stood = length(last.xy) < 3 * unit && last.w > -0.5;
    flowOut[p] = float4(known ? mv : 0, !changes ? 0.0 : known ? -kAstray : stood ? 1.0 : -1.0, known);
}

// Averages trusted motion into ever coarser levels, to fill large holes from.
[numthreads(8, 8, 1)] void CSPull(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    flowOut[id.xy] = flowFwd.SampleLevel(linearClamp, (id.xy + 0.5) / gridSize, 0);
}

// ---------------------------------------------------------------- ground motion

// Close to the camera the ground moves too far and blurs too much to be found
// by matching. But the ground is flat, so its motion follows one formula (a
// homography) that can be fitted where matching did work, further away, and
// extended from there. Guess many from four spots each, keep the one that most
// others agree with, then fit it to all of those.

#define PICKS_X 64
#define PICKS_Y 32
#define PICKS (PICKS_X * PICKS_Y)
#define GUESSES 128
RWByteAddressBuffer picksOut : register(u0);    // (from.xy, to.xy) and weight each
ByteAddressBuffer picks : register(t0);
RWByteAddressBuffer guessesOut : register(u0);  // score, then 3 rows
ByteAddressBuffer guesses : register(t1);
RWByteAddressBuffer planeOut : register(u0);    // support, 3 rows for A to B, 3 for B to A, upper end
ByteAddressBuffer plane : register(t10);

// Coordinates here have their origin in the middle and +-1 at the top and bottom.
float2 ToPlane(float2 pixel) { return (pixel - videoSize * 0.5) * 2 / videoSize.y; }

float2 Project(float3x3 h, float2 p) {
    float3 q = mul(h, float3(p, 1));
    return q.z > 0.05 ? q.xy / q.z : 1e3;
}

// Trusted motion spread over the picture. The ground is in the lower part and
// moves; still things (HUD, sky) must not outvote it.
Texture2D<float2> overlayMask : register(t13);

// Cells are 2x2 texels of the mask.
bool IsOverlay(int2 p) { return overlayMask.SampleLevel(linearClamp, (p + 0.5) / gridSize, 0).y >= kOverlay; }

[numthreads(8, 8, 1)] void CSPick(uint3 id : SV_DispatchThreadID) {
    float2 jitter = frac(float2(id.x * 0.754878 + id.y * 0.569840, id.x * 0.569840 + id.y * 0.754878));
    int2 p = int2((id.xy + jitter) * gridSize / float2(PICKS_X, PICKS_Y));
    float4 f = flowFwd.Load(int3(p, 0));
    float2 from = (p + 0.5) * cell;
    float weight = saturate(length(f.xy) / (videoSize.y / 1080) / 12 - 0.25) * saturate(from.y / videoSize.y * 2.7 - 1);
    uint n = id.y * PICKS_X + id.x;
    picksOut.Store4(n * 20, asuint(float4(ToPlane(from), ToPlane(from + f.xy))));
    picksOut.Store(n * 20 + 16, asuint(f.w < 0.5 || IsOverlay(p) ? 0 : weight));
}

float4 PickAt(uint n) { return asfloat(picks.Load4(n * 20)); }
float PickWeight(uint n) { return asfloat(picks.Load(n * 20 + 16)); }

// 0 = fits perfectly, 1 = not on this plane.
float Misfit(float3x3 h, float4 m) {
    return length(Project(h, m.xy) - m.zw) * 540 / (1.5 + 27 * length(m.zw - m.xy));
}

// Columns that take the unit vectors and their sum to four given points.
float3x3 Basis(float3 a, float3 b, float3 c, float3 d) {
    return float3x3(a * dot(cross(b, c), d), b * dot(cross(c, a), d), c * dot(cross(a, b), d));
}

[numthreads(64, 1, 1)] void CSGuess(uint3 id : SV_DispatchThreadID) {
    float score = 0;
    float3x3 h = 0;
    {
        uint seed = id.x * 7919u + 17u;
        float4 m[4];
        int k;
        [unroll] for (k = 0; k < 4; ++k) {
            uint n = 0;
            [loop] for (int tries = 0; tries < 32; ++tries) {
                seed = seed * 1664525u + 1013904223u;
                n = (seed >> 10) % PICKS;
                if (PickWeight(n) > 0) break;
            }
            m[k] = PickAt(n);
        }
        // h = to * inverse(from), both written as rows of columns.
        float3x3 a = Basis(float3(m[0].xy, 1), float3(m[1].xy, 1), float3(m[2].xy, 1), float3(m[3].xy, 1));
        float3x3 b = Basis(float3(m[0].zw, 1), float3(m[1].zw, 1), float3(m[2].zw, 1), float3(m[3].zw, 1));
        float3x3 inv = float3x3(cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1]));
        h = mul(transpose(b), inv);
        h /= abs(h[2][2]) > 1e-20 ? h[2][2] : 1e-20;
        if (id.x == 0)  // the camera mostly keeps going as it was
            h = float3x3(asfloat(plane.Load3(4)), asfloat(plane.Load3(16)), asfloat(plane.Load3(28)));
        {
            [loop] for (uint n = 0; n < PICKS; ++n) score += PickWeight(n) * saturate(1 - Misfit(h, PickAt(n)));
        }
    }
    uint at = id.x * 40;
    guessesOut.Store(at, asuint(score));
    guessesOut.Store3(at + 4, asuint(h[0]));
    guessesOut.Store3(at + 16, asuint(h[1]));
    guessesOut.Store3(at + 28, asuint(h[2]));
}

// Least squares (Gauss-Newton) over everything that agrees with the best guess.
// 44 sums: the upper triangle of an 8x8 matrix, and the right-hand side.
#define SUMS 44
groupshared float gPart[64][SUMS];
groupshared float3 gHeight[64];  // sums of weight, y, y squared
groupshared float gSum[SUMS];
groupshared float gSupport[64];
groupshared float gWeight64[64];
groupshared float3 gPlane[3];

void SolveStep() {
    float m[8][9];
    int r, c, k, n = 0;
    [unroll] for (r = 0; r < 8; ++r) {
        [unroll] for (c = r; c < 8; ++c, ++n) m[r][c] = m[c][r] = gSum[n];
    }
    [unroll] for (r = 0; r < 8; ++r) {
        m[r][8] = gSum[36 + r];
        m[r][r] = m[r][r] * 1.0001 + 1e-5;
    }
    [unroll] for (k = 0; k < 8; ++k) {
        float inv = 1 / max(m[k][k], 1e-9);
        [unroll] for (c = k; c < 9; ++c) m[k][c] *= inv;
        [unroll] for (r = 0; r < 8; ++r) {
            if (r == k) continue;
            float by = m[r][k];
            [unroll] for (c = k; c < 9; ++c) m[r][c] -= by * m[k][c];
        }
    }
    gPlane[0] += float3(m[0][8], m[1][8], m[2][8]);
    gPlane[1] += float3(m[3][8], m[4][8], m[5][8]);
    gPlane[2] += float3(m[6][8], m[7][8], 0);
}

[numthreads(64, 1, 1)] void CSPlane(uint gi : SV_GroupIndex) {
    uint n;
    int k;
    if (gi == 0) {
        float best = -1;
        uint at = 0;
        [loop] for (n = 0; n < GUESSES; ++n) {
            float s = asfloat(guesses.Load(n * 40));
            if (s > best) { best = s; at = n * 40; }
        }
        [unroll] for (k = 0; k < 3; ++k) gPlane[k] = asfloat(guesses.Load3(at + 4 + k * 12));
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (int round = 0; round < 4; ++round) {
        float sum[SUMS];
        [unroll] for (k = 0; k < SUMS; ++k) sum[k] = 0;
        float support = 0, total = 0;
        float3 height = 0;
        float3x3 h = float3x3(gPlane[0], gPlane[1], gPlane[2]);
        [loop] for (n = gi; n < PICKS; n += 64) {
            float4 m = PickAt(n);
            float w = PickWeight(n), off = Misfit(h, m);
            total += w;
            if (off >= 1) continue;
            support += w * (1 - off);
            height += w * float3(1, m.y, m.y * m.y);
            w *= (1 - off * off) * (1 - off * off);
            float d = 1 / dot(h[2], float3(m.xy, 1));
            float2 to = Project(h, m.xy), e = m.zw - to;
            float3 q = float3(m.xy, 1) * d;
            float ju[8] = {q.x, q.y, q.z, 0, 0, 0, -q.x * to.x, -q.y * to.x};
            float jv[8] = {0, 0, 0, q.x, q.y, q.z, -q.x * to.y, -q.y * to.y};
            int i = 0;
            [unroll] for (int r = 0; r < 8; ++r) {
                [unroll] for (int c = r; c < 8; ++c, ++i) sum[i] += w * (ju[r] * ju[c] + jv[r] * jv[c]);
                sum[36 + r] += w * (ju[r] * e.x + jv[r] * e.y);
            }
        }
        [unroll] for (k = 0; k < SUMS; ++k) gPart[gi][k] = sum[k];
        gSupport[gi] = support;
        gHeight[gi] = height;
        gWeight64[gi] = total;
        GroupMemoryBarrierWithGroupSync();
        if (gi < SUMS) {
            float s = 0;
            [loop] for (n = 0; n < 64; ++n) s += gPart[n][gi];
            gSum[gi] = s;
        }
        GroupMemoryBarrierWithGroupSync();
        if (gi == 0 && round < 3) SolveStep();
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi != 0) return;
    float support = 0, total = 1e-5;
    float3 height = 0;
    [loop] for (n = 0; n < 64; ++n) { support += gSupport[n]; total += gWeight64[n]; height += gHeight[n]; }
    height /= max(height.x, 1e-5);
    float3x3 h = float3x3(gPlane[0], gPlane[1], gPlane[2]);
    float3x3 inv = transpose(float3x3(cross(h[1], h[2]), cross(h[2], h[0]), cross(h[0], h[1])));
    inv /= inv[2][2];
    planeOut.Store(0, asuint(support > 12 ? support / total : 0));
    planeOut.Store3(4, asuint(h._m00_m01_m02));
    planeOut.Store3(16, asuint(h._m10_m11_m12));
    planeOut.Store3(28, asuint(h._m20_m21_m22));
    planeOut.Store3(40, asuint(inv._m00_m01_m02));
    planeOut.Store3(52, asuint(inv._m10_m11_m12));
    planeOut.Store3(64, asuint(inv._m20_m21_m22));
    planeOut.Store(76, asuint(height.y - 1.6 * sqrt(max(height.z - height.y * height.y, 0))));
}

// Loaded by Prepare: does the spot have detail of its own that this cost proves
// was found again? Then it's a thing (shadow, arrow, wheel), not just ground.
bool Unmistakable(float cost) {
    float mean = 0, contrast = 0;
    int i;
    [unroll] for (i = 0; i < TAPS; ++i) mean += gWeight[i] * gWin[i];
    [unroll] for (i = 0; i < TAPS; ++i) contrast += gWeight[i] * abs(gWin[i] - mean);
    return contrast > 0.03 && cost < contrast * 0.5;
}

// Brightness around a spot, without the texture: in shadow or in the light?
float SoftShade(Texture2D<float2> t, float2 pixel) {
    float2 uv = pixel / videoSize, o = 9 * videoSize.y / 1080 / videoSize;
    float sum = t.SampleLevel(linearClamp, uv, 0).y;
    [unroll] for (int i = 0; i < 8; ++i) sum += t.SampleLevel(linearClamp, uv + kDir8[i] * float2(1.5, 0.75) * o, 0).y;
    return sum / 9;
}

// How much that differs between a spot and where this motion takes it.
float Shade(int2 p, float2 mv) {
    float2 at = (p + 0.5) * cell;
    return abs(SoftShade(matchSrc, at) - SoftShade(matchDst, at + mv));
}

// How the ground would move here, in video pixels.
float2 PlaneMotionAt(float2 pixel) {
    uint at = flags & F_BACK ? 40 : 4;
    float3x3 h = float3x3(asfloat(plane.Load3(at)), asfloat(plane.Load3(at + 12)), asfloat(plane.Load3(at + 24)));
    float2 from = ToPlane(pixel);
    return (Project(h, from) - from) * videoSize.y * 0.5;
}
float2 PlaneMotion(int2 p) { return PlaneMotionAt((p + 0.5) * cell); }

bool OnGroundAt(float2 pixel) { return asfloat(plane.Load(0)) > 0 && ToPlane(pixel).y > asfloat(plane.Load(76)); }
bool OnGround(int2 p) { return OnGroundAt((p + 0.5) * cell); }

// Does the ground's motion fit here about as well as anything? Single spots are
// often fooled, so CSCheck asks for the average of the area.
// x: yes, y: could tell, z: brightness where yes.
[numthreads(8, 8, 1)] void CSGround(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    int2 p = int2(id.xy);
    flowOut[p] = 0;
    if (!OnGround(p) || IsOverlay(p)) return;
    float2 ground = PlaneMotion(p), to = ((p + 0.5) * cell + ground) / videoSize;
    if (any(to < 0 || to > 1)) return;
    Prepare(p);
    if (MatchCost(0) < kStill) return;
    bool yes = MatchCost(ground) < MatchCost(flowFwd.Load(int3(p, 0)).xy) + kGround && Shade(p, ground) < kShade * 2;
    flowOut[p] = float4(yes, 1, yes ? matchSrc.SampleLevel(linearClamp, (p + 0.5) / gridSize, 0).y : 0, 0);
}

// ---------------------------------------------------------------- menus

// In a menu one block slides, straight and all together, while the rest stands
// still; or something is replaced at once. Taking for every spot what seems to fit
// best gets that wrong: rows of a list look alike, and what's new has no match at
// all, only luck. So first find out what the whole picture does.
#define BINS 512  // for each direction, of 4 pixels (at 1080p), standing still in the middle
RWByteAddressBuffer countsOut : register(u0);  // cells: still, changing, lost, moving; then for every bin how many, and the sum of their motion
ByteAddressBuffer counts : register(t0);

[numthreads(8, 8, 1)] void CSCount(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    float changes = movingMask.SampleLevel(linearClamp, (id.xy + 0.5) / gridSize, 0);
    if (changes == 0) countsOut.InterlockedAdd(0, 1);
    if (changes <= 0.3) return;
    countsOut.InterlockedAdd(4, 1);
    float4 f = flowFwd.Load(int3(id.xy, 0));
    if (f.w < 0.5) {
        countsOut.InterlockedAdd(8, 1);
        return;
    }
    float2 mv = f.xy * 1080 / videoSize.y, far = abs(mv);
    if (max(far.x, far.y) < 2) return;
    countsOut.InterlockedAdd(12, 1);
    if (min(far.x, far.y) > 1 + 0.03 * max(far.x, far.y)) return;
    bool down = far.y > far.x;
    float way = down ? mv.y : mv.x;
    int bin = clamp(int(floor(way / 4)) + BINS / 2, 1, BINS - 2) + (down ? BINS : 0);
    countsOut.InterlockedAdd(16 + bin * 8, 1);
    countsOut.InterlockedAdd(20 + bin * 8, asuint(int(round(way * 16))));
}

// Goes behind the ground's motion. What it is, and how the block slides from A to B.
#define NO_MENU 0u
#define SLIDES 1u
#define REPLACED 2u
[numthreads(1, 1, 1)] void CSMenu() {
    float all = gridSize.x * gridSize.y;
    const float4 n = counts.Load4(0);
    uint most = 0;
    float way = 0;
    bool down = false;
    uint4 ways = 0;  // left, right, up, down
    [loop] for (uint bin = 1; bin < BINS * 2 - 1; ++bin) {
        uint2 a = counts.Load2(8 + bin * 8), b = counts.Load2(16 + bin * 8), c = counts.Load2(24 + bin * 8);
        uint many = a.x + b.x + c.x;
        const int side = int(bin % BINS) - BINS / 2;
        if (side < -1 || side > 0) ways += b.x * (bin >= BINS ? uint4(0, 0, side < 0, side > 0) : uint4(side < 0, side > 0, 0, 0));
        if (many > most) {
            most = many;
            way = asint(a.y + b.y + c.y) / 16.0 / many;
            down = bin >= BINS;
        }
    }
    // From the last pair: how much changed, how often in a row something was replaced,
    // and for how long this still counts as a menu.
    const uint3 past = planeOut.Load3(100);
    // A slow pan over a still sky slides as well, but no camera leaps like a list does
    // while so much of the picture doesn't change at all. Only then is it surely a menu.
    const uint sure = planeOut.Load(132);
    uint kind = NO_MENU;
    if (n.x > kMenuStill * all) {
        if (most > kSlides * n.w && abs(way) > (sure > 0 ? 2 : 6) && most > 0.002 * all) kind = SLIDES;
        else if (n.y > 0.2 * all) {
            // Rows found moving both ways at once: it went further than it looks, and
            // they were taken for one another.
            const bool torn = max(min(ways.x, ways.y), min(ways.z, ways.w)) > 0.15 * n.w && max(ways.x + ways.y, ways.z + ways.w) > 0.6 * n.w;
            // An explosion can't be followed either, but goes on for longer. So only
            // for a moment, or while there was a menu just now.
            const bool sudden = n.y > 2 * past.x || past.y > 0;
            if ((torn || n.z > kReplaced * n.y) && (past.z > 0 || (sudden && past.y < 3))) kind = REPLACED;
        }
    }
    planeOut.Store(80, kind);
    // A leap across the screen, or back and forth, needs more proof.
    const float2 slide = kind == SLIDES ? down ? float2(0, way) : float2(way, 0) : 0, last = asfloat(planeOut.Load2(116));
    const float2 far = float2(length(slide), length(last));
    const bool leaps = far.y > 0 && (dot(slide, last) <= 0 || max(far.x, far.y) > 2.5 * min(far.x, far.y) + 20);
    // Another menu, or the other way: what CSWindow gathered doesn't count any more.
    if (kind == SLIDES && (past.z == 0 || down != (planeOut.Load(128) != 0))) planeOut.Store2(124, uint2(planeOut.Load(124) + 1, down));
    // Going on as it did hardly needs any. (Rows can look alike, so where they went
    // is anyone's guess otherwise.)
    const bool goesOn = dot(slide, last) > 0 && far.x > 0.6 * far.y && far.x < 1.25 * far.y;
    planeOut.Store(112, asuint(goesOn ? kHoldsUp.x : leaps ? kHoldsUp.y : lerp(kHoldsUp.x, kHoldsUp.y, saturate((far.x - 80) / 100))));
    if (kind != REPLACED) planeOut.Store2(116, asuint(slide));
    planeOut.Store4(84, uint4(asuint(slide * videoSize.y / 1080), 0, 0));
    planeOut.Store(136, n.x > kMenuStill * all);  // read back by FrameGen::LookForMenu
    planeOut.Store(132, kind == SLIDES && abs(way) > 25 ? 240 : max(sure, 1) - 1);
    planeOut.Store3(100, uint3(n.y, kind == REPLACED ? past.y + 1 : 0, kind == SLIDES && abs(way) > 12 ? 120 : max(past.z, 1) - 1));
}

float2 Slide() { return asfloat(plane.Load2(84)) * (flags & F_BACK ? -1 : 1); }

// Per block of 16x16 cells. x: how much changes, y: of that lost, z: sliding along.
RWTexture2D<float4> blocksOut : register(u0);

[numthreads(8, 8, 1)] void CSBlocks(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize)) || plane.Load(80) != SLIDES) return;
    const float2 slide = Slide();
    float3 sum = 0;
    [loop] for (int i = 0; i < 256; ++i) {
        int2 p = int2(id.xy) * 16 + int2(i & 15, i >> 4);
        if (movingMask.Load(int3(p * 2, 0)) < 0.3) continue;
        float4 f = flowFwd.Load(int3(p, 0));
        sum += float3(1, f.w < 0.5, f.w > 0.5 && length(f.xy - slide) < 4 * videoSize.y / 1080);
    }
    blocksOut[id.xy] = float4(sum / 256, 0);
}

// What slides does so in whole lines, from where it comes into sight to where it
// goes out of it, even if only part of it was recognised. Sets w for those blocks.
Texture2D<float4> blocksIn : register(t0);
RWByteAddressBuffer totalsOut : register(u1);  // = plane, from byte 92: seen sliding, and how much there is

[numthreads(1, 1, 1)] void CSLines(uint3 id : SV_DispatchThreadID) {
    if (totalsOut.Load(80) != SLIDES) return;
    const float2 slide = asfloat(totalsOut.Load2(84)) * (flags & F_BACK ? -1 : 1);
    const bool down = slide.x == 0;
    const int count = int(down ? gridSize.y : gridSize.x);
    if (int(id.x) >= int(down ? gridSize.x : gridSize.y)) return;
    const float far = dot(slide, 1) / cell / 16;  // in blocks
    int from = 0;
    [loop] while (from < count) {
        int to = from;
        [loop] while (to < count) {
            float4 b = blocksIn.Load(int3(down ? int2(id.x, to) : int2(to, id.x), 0));
            if (b.x < 0.04 && blocksIn.Load(int3(down ? int2(id.x, to + 1) : int2(to + 1, id.x), 0)).x < 0.04) break;
            ++to;
        }
        const int reach = int(ceil(abs(far))) + 1;  // no further from where it was seen than it slides
        float2 total = 0;
        [loop] for (int i = from; i < to; ++i) {
            const int2 at = down ? int2(id.x, i) : int2(i, id.x);
            const float4 b = blocksIn.Load(int3(at, 0));
            bool slides = false;
            [loop] for (int k = max(from, i - reach); k <= min(to - 1, i + reach) && !slides; ++k) {
                [unroll] for (int side = -1; side <= 1; ++side) {  // a line with little in it goes by the ones beside it
                    const float4 near = blocksIn.Load(int3(down ? int2(int(id.x) + side, k) : int2(k, int(id.x) + side), 0));
                    slides = slides || (near.z > 0.25 * near.x && near.x > 0.04);
                }
            }
            blocksOut[at] = float4(b.xyz, slides);
            if (slides && i + 0.5 + far > from && i + 0.5 + far < to) total += float2(b.z, b.x);  // the rest goes out of sight
        }
        if (!(flags & F_BACK)) {
            totalsOut.InterlockedAdd(92, uint(total.x * 256));
            totalsOut.InterlockedAdd(96, uint(total.y * 256));
        }
        from = to + 1;
    }
}

// What a menu is made of, twice as fine as the cells. x: only makes sense sliding,
// seen from A, y: from B, z: how much changed on the spot, w: may be part of what
// slides (if it's new, or goes out of sight), so doesn't stand still.
Texture2D<float2> frameA : register(t0);
Texture2D<float2> frameB : register(t1);
Texture2D<float4> linesA : register(t2);  // CSLines from either side
Texture2D<float4> linesB : register(t3);
RWTexture2D<float4> layersOut : register(u0);
RWTexture2D<float4> placesOut : register(u1);  // x: within the window it's seen through, y: detail that stands still, like a title, z: near what slides, w: how much detail
RWByteAddressBuffer windowOut : register(u0);
ByteAddressBuffer window : register(t4);  // for every line along the slide: from, to, and for which menu
Texture2D<float4> layersIn : register(t0);

[numthreads(8, 8, 1)] void CSLayers(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize)) || plane.Load(80) != SLIDES || plane.Load(132) == 0) return;
    const float2 uv = (id.xy + 0.5) / gridSize, move = asfloat(plane.Load2(84)) / videoSize;
    float change = 0, fromA = 0, fromB = 0, lo = 1, hi = 0;
    float4 fine = 0;  // the same for the fine detail alone, whatever lies below: change, from A, from B, how much
    [unroll] for (int k = 0; k < 9; ++k) {
        const float2 q = uv + (int2(k % 3, k / 3) - 1) / gridSize;
        const float2 a = frameA.SampleLevel(linearClamp, q, 0), b = frameB.SampleLevel(linearClamp, q, 0);
        const float2 ahead = frameB.SampleLevel(linearClamp, q + move, 0), behind = frameA.SampleLevel(linearClamp, q - move, 0);
        change += abs(a.y - b.y) / 9;
        fromA += abs(a.y - ahead.y) / 9;
        fromB += abs(b.y - behind.y) / 9;
        lo = min(lo, a.y);
        hi = max(hi, a.y);
        fine += float4(abs(a.x - b.x), abs(a.x - ahead.x), abs(b.x - behind.x), abs(a.x) + abs(b.x)) / 9;
    }
    const float2 tint = tintSrc.SampleLevel(linearClamp, uv, 0), other = tintDst.SampleLevel(linearClamp, uv, 0);
    change += 0.3 * dot(abs(tint - other), 1);
    fromA += 0.3 * dot(abs(tint - tintDst.SampleLevel(linearClamp, uv + move, 0)), 1);
    fromB += 0.3 * dot(abs(other - tintSrc.SampleLevel(linearClamp, uv - move, 0)), 1);
    float2 size;
    linesA.GetDimensions(size.x, size.y);
    const float2 block = (id.xy + 0.5) / 32 / size;
    float slides = 0;
    [unroll] for (int n = 4; n < 8; ++n)
        slides = max(slides, max(linesA.SampleLevel(linearClamp, block + kDir8[n] * 0.75 / size, 0).w, linesB.SampleLevel(linearClamp, block + kDir8[n] * 0.75 / size, 0).w));
    const bool stands = change < 0.35 * min(fromA, fromB) + 0.006;
    layersOut[id.xy] = float4(fromA < 0.6 * change - 0.001, fromB < 0.6 * change - 0.001, saturate(change * 4), slides > 0.4 && !stands);
    const bool down = move.x == 0;
    const int at = int(down ? id.y : id.x), line_ = int(down ? id.x : id.y), last = int(down ? gridSize.x : gridSize.y) - 1;
    int from = 1 << 20, to = -1;
    [loop] for (int i = -12; i <= 12; i += 3) {
        const int3 w = asint(window.Load3(clamp(line_ + i, 0, last) * 12));
        if (uint(w.z) != plane.Load(124)) continue;
        from = min(from, w.x);
        to = max(to, w.y);
    }
    const bool ahead = all(uv + move > 0 && uv + move < 1), behind = all(uv - move > 0 && uv - move < 1);
    const float slid = min(ahead ? fine.y : 1, behind ? fine.z : 1);  // (out of sight: can't tell, so only if it's plain to see)
    const bool stays = fine.w > 0.015 && fine.x < 0.25 * fine.w && fine.x < 0.5 * (ahead || behind ? slid : 0) ;
    placesOut[id.xy] = float4(at >= from && at <= to, stays, saturate(slides * 4 - 1), hi - lo);
}

// What stands still, made ready for drawing. x: a title is here or right beside, y: is
// here, or it's enclosed by one, like the inside of a line, z: a whole bar with a
// pattern, that one may see through, w: the window.
Texture2D<float4> placesIn : register(t0);

[numthreads(8, 8, 1)] void CSBars(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize)) || plane.Load(80) != SLIDES || plane.Load(132) == 0) return;
    const int2 p = int2(id.xy), last = int2(gridSize) - 1;
    const float4 own = placesIn.Load(int3(p, 0));
    float beside = own.y, inside = own.y, share = 0;
    int i;
    [unroll] for (i = 0; i < 8; ++i) beside = max(beside, placesIn.Load(int3(clamp(p + kDir8[i] * 2, int2(0, 0), last), 0)).y);
    [unroll] for (i = 0; i < 8; i += 2)
        inside = max(inside, min(placesIn.Load(int3(clamp(p + kDir8[i] * 2, int2(0, 0), last), 0)).y, placesIn.Load(int3(clamp(p - kDir8[i] * 2, int2(0, 0), last), 0)).y));
    [loop] for (i = 0; i < 49; ++i) share += placesIn.Load(int3(clamp(p + (int2(i % 7, i / 7) - 3) * 3, int2(0, 0), last), 0)).y / 49;
    layersOut[id.xy] = float4(beside, inside, smoothstep(0.25, 0.4, share), own.x);
}

// The window through which the block is seen: on every line along its way, from
// where to where anything was seen sliding, ever since this menu began to.
[numthreads(1, 1, 1)] void CSWindow(uint3 id : SV_DispatchThreadID) {
    if (plane.Load(80) != SLIDES || plane.Load(132) == 0) return;
    const bool down = plane.Load(84) == 0;
    const int line_ = int(id.x + id.y * 60), count = int(down ? gridSize.y : gridSize.x);
    if (line_ >= int(down ? gridSize.x : gridSize.y)) return;
    int from = 1 << 20, to = -1;
    [loop] for (int i = 0; i < count; ++i) {
        const float4 l = layersIn.Load(int3(down ? int2(line_, i) : int2(i, line_), 0));
        if (max(l.x, l.y) < 0.5) continue;
        from = min(from, i);
        to = max(to, i);
    }
    const uint which = plane.Load(124);
    const int3 past = asint(windowOut.Load3(line_ * 12));
    if (uint(past.z) == which) {
        from = min(from, past.x);
        to = max(to, past.y);
    }
    windowOut.Store3(line_ * 12, uint3(asuint(from), asuint(to), which));
}

// ---------------------------------------------------------------- filling in

Texture2D<float4> trusted[4] : register(t5);  // [0] at grid size, the others 4, 8 and 16 times coarser
Texture2D<float4> blocks : register(t9);      // CSBlocks
Texture2D<float4> groundNear : register(t11);  // CSGround averaged over about 60 pixels...
Texture2D<float4> groundWide : register(t12);  // ...and 240

// Something can be replaced at once: a picture in a menu, a line of text. Most of
// what changes there can't be followed, and what can is luck, while the
// surroundings stand still. Moving it would only show scraps of both.
float Followed(float4 t) { return clamp((1 - t.w - t.z) / kAstray, 0, t.w); }  // part of an area that moves and is trusted
bool Astray(float4 t) { return t.z > 0 && 1 - t.w > kAstrayShare; }

bool Replaced(float2 uv) {
    float2 block;
    trusted[3].GetDimensions(block.x, block.y);
    block = 1 / block;
    float4 wide = 0;
    int i;
    [unroll] for (i = 4; i < 8; ++i) wide += 0.25 * trusted[3].SampleLevel(linearClamp, uv + kDir8[i] * block, 0);
    // Beside something small and fast a lot can't be followed either: what it covers.
    // But then the wider area has as much that can.
    if (wide.z < 0.5 * (1 - wide.w) || !(Astray(trusted[2].SampleLevel(linearClamp, uv, 0)) || Astray(trusted[3].SampleLevel(linearClamp, uv, 0)) || Astray(wide)))
        return false;
    // Every way, the first area that is certain: does it stand still?
    static const int kSteps[6] = {1, 2, 3, 5, 7, 10};
    int stands = 0, moves = 0;
    [loop] for (i = 0; i < 8; ++i) {
        [loop] for (int s = 0; s < 6; ++s) {
            float2 q = uv + kDir8[i] * kSteps[s] * block;
            if (any(q < 0 || q > 1)) break;
            float4 t = trusted[3].SampleLevel(linearClamp, q, 0);
            if (t.w < 0.8) continue;
            float followed = Followed(t);
            moves += followed > 0.1;
            stands += t.w - followed > 0.8;
            break;
        }
    }
    return stands > moves * 4;
}

// A page or a row that slides out of the picture: what's further inside, straight
// up, down or to the side, moves this way, and that takes this spot out as well.
bool Leaves(int2 p, out float2 mv) {
    static const int kFar[11] = {3, 8, 14, 22, 32, 46, 64, 90, 128, 180, 240};
    const int2 maxC = int2(gridSize) - 1;
    int nearest = 1000;
    mv = 0;
    [loop] for (int i = 0; i < 4; ++i) {
        [loop] for (int s = 0; s < 11 && kFar[s] < nearest; ++s) {
            int2 q = p + kDir8[i] * kFar[s];
            if (any(q < 0 || q > maxC)) break;
            float4 t = trusted[0].Load(int3(q, 0));
            float2 to = (p + 0.5) * cell + t.xy;
            if (t.w < 0.5 || dot(t.xy, kDir8[i]) > -4 * videoSize.y / 1080 || all(to > 0 && to < videoSize)) continue;
            if (Followed(trusted[2].SampleLevel(linearClamp, (q + 0.5) / gridSize, 0)) < 0.4) continue;  // just luck
            nearest = kFar[s];
            mv = t.xy;
            break;
        }
    }
    return nearest < 1000;
}

// Replaces untrusted motion: from a similar-looking trusted spot nearby, else a
// smooth blend of the wider area. Moving together a little wrong looks far
// better than tearing. w = 1 where the spot is hidden in the other frame, -1 where
// it was replaced; a little less if a match was found all the same, so that CSCut
// doesn't take a menu for a cut.
[numthreads(8, 8, 1)] void CSCheck(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    int2 p = int2(id.xy), maxC = int2(gridSize) - 1;
    float4 f = flowFwd.Load(int3(p, 0));
    if (IsOverlay(p)) {
        flowOut[p] = 0;
        return;
    }
    const float unit = videoSize.y / 1080;
    const bool onGround = OnGround(p);
    const float2 ground = onGround ? PlaneMotion(p) : 0, to = ((p + 0.5) * cell + ground) / videoSize;
    const bool leaves = any(to < 0 || to > 1);
    float2 uv = (p + 0.5) / gridSize;
    float own = matchSrc.SampleLevel(linearClamp, uv, 0).y, shade = SoftShade(matchSrc, (p + 0.5) * cell);
    const float2 ownTint = tintSrc.Load(int3(p, 0));
    // Is this area ground, and does this spot look like it?
    float4 area = groundNear.SampleLevel(linearClamp, uv, 0) + 0.1 * groundWide.SampleLevel(linearClamp, uv, 0);
    // Along the edge nothing could be compared: ask further around.
    if (area.y < 0.1) {
        [unroll] for (int k = 0; k < 8; ++k) area += 0.02 * groundWide.SampleLevel(linearClamp, uv + kDir8[k] * float2(0.12, 0.2), 0);
    }
    bool likely = onGround && area.x > kGroundShare * area.y && abs(shade - area.z / max(area.x, 1e-4)) < kShade * 2.5;
    const uint menu = plane.Load(80);
    [branch] if (menu != NO_MENU && movingMask.SampleLevel(linearClamp, uv, 0) > 0.3) {
        const float certain = Mismatch(p) >= kMismatch ? 1 : 0.98;
        Prepare(p);
        const float stays = MatchCost(0);
        // As it is, unless it only got brighter or darker: that's a soft change.
        const float4 asItIs = float4(0, 0, f.z, stays < kNoMatch ? 0 : -certain);
        if (menu == REPLACED) {
            flowOut[p] = asItIs;
            return;
        }
        const float2 slide = Slide();
        const float4 known = trusted[0].Load(int3(p, 0));
        const uint2 total = plane.Load2(92);  // seen sliding, of all there is
        const bool holdsUp = total.x > asfloat(plane.Load(112)) * total.y;
        if (known.w > 0.5 && (length(known.xy) < unit || (holdsUp && length(known.xy - slide) < 4 * unit))) {
            flowOut[p] = float4(known.xy, f.z, 0);
            return;
        }
        float2 size;
        blocks.GetDimensions(size.x, size.y);
        float4 wide = 0;
        [unroll] for (int k = 4; k < 8; ++k) wide += blocks.SampleLevel(linearClamp, ((p + 0.5) / 16 + kDir8[k] * 0.5) / size, 0);
        if (wide.w > 1.5) {  // it's part of what slides, whether it has a match or not
            const float2 end = (p + 0.5) * cell + slide;
            const bool away = any(end < 0 || end > videoSize);
            const float fits = MatchCost(slide);
            if (!holdsUp || stays < (away ? kNoMatch * 0.5 : fits * 0.7)) flowOut[p] = asItIs;  // like a title laid over it
            else if (away) flowOut[p] = float4(slide, f.z, certain);
            else flowOut[p] = float4(slide, f.z, fits < kNoMatch * 1.7 ? 0 : -certain);
            return;
        }
        if (wide.y > kReplaced * wide.x) {
            flowOut[p] = asItIs;
            return;
        }
    }
    const bool replaced = Replaced(uv);
    if (trusted[0].Load(int3(p, 0)).w > 0.5 && !replaced) {
        // Blurred ground can agree on the wrong thing, too.
        bool swap = false;
        if (likely && length(ground - f.xy) > 3 * unit) {
            Prepare(p);
            if (MatchCost(0) > kStill && !Unmistakable(f.z))
                swap = leaves || (MatchCost(ground) < f.z + kLikelyTrusted && Shade(p, ground) < Shade(p, f.xy) + kShade);
        }
        flowOut[p] = swap ? float4(ground, f.z, leaves) : float4(f.xyz, 0);
        return;
    }
    static const int kRing[8] = {1, 2, 3, 5, 8, 14, 22, 32};
    float2 fill = f.xy;
    float bestW = 0, near = 0, onPlane = 0;
    int i;
    [loop] for (int r = 0; r < 8 && (r < 5 || bestW == 0); ++r) {
        [loop] for (i = 0; i < 8; ++i) {
            int2 q = p + kDir8[i] * kRing[r];
            if (any(q < 0 || q > maxC)) continue;
            float4 t = trusted[0].Load(int3(q, 0));
            if (t.w < 0.5) continue;
            float2 tint = abs(tintSrc.Load(int3(q, 0)) - ownTint);
            float unlike = abs(matchSrc.SampleLevel(linearClamp, (q + 0.5) / gridSize, 0).y - own) + kUnlikeTint * (tint.x + tint.y);
            if (onGround) {  // only what looks alike has a say: shadows stay with what casts them
                float say = exp(-unlike * 20);
                near += say;
                onPlane += say * (length(PlaneMotion(q) - t.xy) < 2 * unit + 0.1 * length(t.xy));
            }
            float w = exp(-unlike * 4.0) / (kRing[r] + 1.0);
            if (w > bestW) { bestW = w; fill = t.xy; }
        }
    }
    // What the surroundings do, from as near as anything is known.
    float left = 1;
    float2 around = 0;
    [unroll] for (i = 1; i < 5; ++i) {
        float4 t = trusted[min(i, 3)].SampleLevel(linearClamp, uv, 0);
        float w = left * saturate(t.w * 6.0);
        around += t.xy / max(t.w, 1e-4) * w;
        left -= w;
    }
    around = left < 0.98 ? around / (1 - left) : 0;
    // Next to nothing could be followed here, like in an explosion: whatever was
    // found is luck. (Unless it's because everything moves out of the picture.)
    const float2 goes = ((p + 0.5) * cell + (bestW > 0 ? fill : around)) / videoSize;
    const bool lost = all(goes > 0 && goes < 1) && trusted[3].SampleLevel(linearClamp, uv, 0).w < 0.4;
    if (lost || bestW == 0) fill = around;
    bool hidden = Mismatch(p) >= kMismatch;
    Prepare(p);
    float fillCost = MatchCost(fill);
    float ownCost = MatchCost(f.xy);
    if (!hidden) {  // matches fine, just has no backing: keep it if it's clearly something of its own
        if (!lost && fillCost > ownCost + kDistinct) { fill = f.xy; fillCost = ownCost; }
    }
    [branch] if (onGround && (!lost || leaves || likely || MatchCost(ground) < min(ownCost, fillCost)) && MatchCost(0) > kStill && !Unmistakable(min(ownCost, fillCost))) {
        // Leaving the picture: nothing to compare, so go by what's around.
        bool fits = leaves ? likely || (near > 0 && onPlane >= near * 0.5)
                           : MatchCost(ground) < fillCost + (likely ? kLikely : 0) && Shade(p, ground) < Shade(p, fill) + kShade;
        if (fits && !(near > 0.5 && onPlane < near * 0.15 && !likely)) {
            flowOut[p] = float4(ground, f.z, leaves);
            return;
        }
    }
    [branch] if (replaced || bestW == 0 || min(fillCost, ownCost) > kNoMatch || trusted[2].SampleLevel(linearClamp, uv, 0).w < 0.4) {
        float2 away;
        if (Leaves(p, away)) {
            flowOut[p] = float4(away, f.z, hidden ? 1 : 0.98);
            return;
        }
    }
    if (replaced) {
        flowOut[p] = float4(0, 0, f.z, hidden ? -1 : -0.98);
        return;
    }
    flowOut[p] = float4(fill, f.z, hidden);
}

// Totals for the whole picture, to recognise cuts between scenes, and small
// changes that can't be followed.
RWByteAddressBuffer statsOut : register(u0);

[numthreads(8, 8, 1)] void CSCut(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    float4 f = flowFwd.Load(int3(id.xy, 0));
    statsOut.InterlockedAdd(0, uint(saturate(f.z * 4.0) * 255.0));
    statsOut.InterlockedAdd(4, abs(f.w) > 0.99 ? 255u : 0u);
    statsOut.InterlockedAdd(8, 255u);
    if (movingMask.SampleLevel(linearClamp, (id.xy + 0.5) / gridSize, 0) > 0.5) {
        statsOut.InterlockedAdd(12, 1);
        if (abs(f.w) > 0.5 || f.z > 0.03) statsOut.InterlockedAdd(16, 1);
    }
}

// ---------------------------------------------------------------- per drawn frame

Texture2D<float4> flowAB : register(t2);
Texture2D<float4> flowBA : register(t3);
RWTexture2D<uint> splatA : register(u1);
RWTexture2D<uint> splatB : register(u2);

// Two things can cross a spot between the frames, both seen before and after: a
// leg, and the ground rushing by behind it. The one in front is what moves unlike
// the wider surroundings. (Not simply the faster one: cameras follow the player.)
Texture2D<float4> wideAB : register(t8);  // trusted motion averaged over about 130 pixels
Texture2D<float4> wideBA : register(t9);

float Apart(Texture2D<float4> wide, float2 uv, float2 mv) {
    float4 t = wide.SampleLevel(linearClamp, uv, 0);
    return t.w > 0.05 ? length(mv - t.xy / t.w) * 1080 / videoSize.y : 0;
}

uint Pack(float4 f, uint2 p, float apart) {
    // Trustworthy and well matched wins, then what's in front.
    float score = (f.w > 0.5 ? 0.0 : 0.5) + 0.2 * saturate(1.0 - f.z * 12.0) + 0.3 * saturate(apart / 48.0);
    return (uint(1.0 + score * 4094.0) << 20) | (p.y * uint(gridSize.x) + p.x);
}

// Throw every motion vector to where it is at this moment.
[numthreads(8, 8, 1)] void CSSplat(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    float4 a = flowAB.Load(int3(id.xy, 0)), b = flowBA.Load(int3(id.xy, 0));
    int2 pa = int2(floor(id.xy + 0.5 + a.xy * phase / cell));
    int2 pb = int2(floor(id.xy + 0.5 + b.xy * (1 - phase) / cell));
    int2 size = int2(gridSize);
    float2 uv = (id.xy + 0.5) / gridSize;
    if (all(pa >= 0 && pa < size)) InterlockedMax(splatA[pa], Pack(a, id.xy, Apart(wideAB, uv, a.xy)));
    if (all(pb >= 0 && pb < size)) InterlockedMax(splatB[pb], Pack(b, id.xy, Apart(wideBA, uv, b.xy)));
}

Texture2D<uint> splatInA : register(t4);
Texture2D<uint> splatInB : register(t5);

static float2 gBest, gVis;
static float gBestCost, gShade, gSpeed, gDiff;
static bool gStays, gCovers, gMarked;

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
    diff = diff / 9.0 + kTint * TintChange(tintSrc.SampleLevel(linearClamp, ua, 0), ub * videoSize);
    // Seen in both frames: they must agree. Seen in one: plausible if that frame
    // knows this spot gets hidden, less so if not. Seen in neither: last resort.
    // Passing under an overlay counts as hidden, too.
    float both = min(va, vb), one = max(va * max(fa.w, 0.5), vb * max(fb.w, 0.5));
    bool under = any(mv != 0) && max(overlayMask.SampleLevel(linearClamp, ua, 0).y, overlayMask.SampleLevel(linearClamp, ub, 0).y) > 0.2;
    if (under) one = 1;
    // Marked in CSCheck: it has no match, but this is what it does.
    const bool marked = any(mv != 0) && ((va > 0.5 && fa.w < -0.5) || (vb > 0.5 && fb.w < -0.5));
    float cost = lerp(lerp(0.30 + diff, 0.10, one), marked ? min(diff, 0.02) : diff, both);
    if (both > 0) cost += kBehind * both * saturate(1 - Apart(wideAB, ua, mv) / kInFront);
    // The ground lies below everything, so it can't pass over a spot that looks
    // the same in both frames (a shadow, the player) but different from it.
    float2 from = center - mv * phase;
    if (gStays && !under && gSpeed < 0.5 * length(mv) && OnGroundAt(from) &&
        length(PlaneMotionAt(from) - mv) < 2 * videoSize.y / 1080 + 0.05 * length(mv)) {
        float ground = all(ua >= 0 && ua <= 1) ? SoftShade(matchSrc, ua * videoSize) : SoftShade(matchDst, ub * videoSize);
        if (abs(ground - gShade) > kCoverShade) {
            cost += 1;
            gCovers = true;
        }
    }
    if (cost < gBestCost) {
        gBestCost = cost;
        gDiff = diff;
        gBest = mv;
        gMarked = marked;
        gVis = float2(va, vb);
    }
}

// xy = motion through this spot, z = how visible it is in A, w = in B. Both 2 where
// it was replaced.
[numthreads(8, 8, 1)] void CSResolve(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    float2 center = (id.xy + 0.5) * cell;
    int2 maxC = int2(gridSize) - 1;
    uint w = uint(gridSize.x);
    gBestCost = 1e9;
    gBest = 0;
    gDiff = 0;
    gVis = 0;
    float shadeA = SoftShade(matchSrc, center), shadeB = SoftShade(matchDst, center);
    gShade = (shadeA + shadeB) * 0.5;
    gStays = abs(shadeA - shadeB) < 0.05;
    gSpeed = min(length(flowAB.Load(int3(id.xy, 0)).xy), length(flowBA.Load(int3(id.xy, 0)).xy));  // how fast this very spot moves
    gCovers = false;
    // Replaced at once: nothing to move, show it as it is. PSWarp knows it by the 2.
    const float4 ownA = flowAB.Load(int3(id.xy, 0)), ownB = flowBA.Load(int3(id.xy, 0));
    if ((ownA.w < -0.5 && all(ownA.xy == 0)) || (ownB.w < -0.5 && all(ownB.xy == 0))) {
        flowOut[id.xy] = float4(0, 0, 2, 2);
        return;
    }
    gMarked = false;
    Consider(center, 0);
    [loop] for (int i = 0; i < 9; ++i) {
        int3 q = int3(clamp(int2(id.xy) + int2(i % 3, i / 3) - 1, int2(0, 0), maxC), 0);
        uint a = splatInA.Load(q), b = splatInB.Load(q), ia = a & 0xfffff, ib = b & 0xfffff;
        if (a) Consider(center, flowAB.Load(int3(ia % w, ia / w, 0)).xy);
        if (b) Consider(center, -flowBA.Load(int3(ib % w, ib / w, 0)).xy);
    }
    // Where the frames show different things, like a hand that turned, fading
    // would show both at once, see-through. Better to lean on the nearer one, if
    // the spot is within the picture there.
    float differ = smoothstep(kDiffer.x, kDiffer.y, gDiff), later = (phase - 0.5) * 12;
    const float2 inA = (center - gBest * phase) / videoSize, inB = (center + gBest * (1 - phase)) / videoSize;
    if (all(inA > 0 && inA < 1) && all(inB > 0 && inB < 1)) gVis *= 1 - differ * saturate(float2(later, -later));
    if (gCovers) {  // so something lies over the ground here: say so, or the ground around would take it back
        if (gBestCost >= 0.3) gBest = 0;
        gVis = 1;
    }
    if (gMarked) gVis = 2;
    flowOut[id.xy] = float4(gBest, gVis);
}

// ---------------------------------------------------------------- final image

Texture2D<float4> colorA : register(t0);
Texture2D<float4> colorB : register(t1);
Texture2D<float4> flowMid : register(t2);
ByteAddressBuffer stats : register(t3);
Texture2D<float2> cover : register(t4);  // from CSCover

Texture2D<float4> layers : register(t5);  // from CSLayers
Texture2D<float4> places : register(t6);
Texture2D<float4> bars : register(t7);  // from CSBars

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

// Fades a frame out where the motion reaches its edge, or a line would show
// where one frame ends and only the other goes on.
float Inside(float2 p, float2 mv) {
    float2 d = min(p, videoSize - p);
    return saturate(min(d.x, d.y) / (1 + 0.3 * length(mv)));
}

float2 Cover(float2 p) { return cover.SampleLevel(linearClamp, p / videoSize, 0); }

// What lies under an overlay or beyond the edge can't be seen in that frame.
float Visible(float2 p, float2 mv) { return dot(mv, mv) < 4 ? 1 : (1 - Cover(p).y) * Inside(p, mv); }

// Where only one frame reaches, the other has nothing to add but its smeared border.
void UseInside(float2 pa, float2 pb, float2 mv, inout float3 a, inout float3 b) {
    if (dot(mv, mv) < 4) return;
    float inA = Inside(pa, mv), inB = Inside(pb, mv);
    float3 was = a;
    a = lerp(b, a, saturate(inA / max(inB, 1e-3)));
    b = lerp(was, b, saturate(inB / max(inA, 1e-3)));
}

// How far to lean from frame A to B. Both visible: cross-fade. Otherwise lean on
// the one that can see it.
float Lean(float2 vis) {
    float wa = (1 - phase) * (vis.x + 0.02), wb = phase * (vis.y + 0.02);
    return wb / (wa + wb);
}

// What the picture would be from either frame alone.
struct Pair {
    float4 a : SV_Target0;  // from A, and how far to lean to B
    float4 b : SV_Target1;  // from B, and how well either frame can see this spot
};

Pair Same(float3 color) {
    Pair o = {float4(color, 0.5), float4(color, 1)};
    return o;
}

// Two views of the same thing: mixed as time goes by. Of different things: the
// nearer one, or the one that has it at all.
float3 Either(float3 a, float3 b, float seenA, float seenB) {
    const float differ = smoothstep(0.05, 0.12, dot(abs(a - b), 1.0 / 3)), better = seenB / (seenA + seenB + 1e-5);
    const float lean = lerp(phase, phase < 0.5 ? 0 : 1, differ);
    return lerp(a, b, lerp(lean, saturate((better - 0.5) * 3 + 0.5), differ * smoothstep(0.2, 0.4, abs(better - 0.5))));
}

// A menu needs no guessing: every spot shows either what stands still there or the
// block that slides, as one piece. Decided at half size, for every picture drawn.
// x: slides, y: rather from B, z: how much of this is certain here, w: fades.
RWTexture2D<float4> chosenOut : register(u0);
Texture2D<float4> chosenIn : register(t0);

[numthreads(8, 8, 1)] void CSChoose(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize)) || plane.Load(80) != SLIDES || plane.Load(132) == 0) return;
    const float4 place = places.Load(int3(id.xy, 0));  // within the window, a title laid over it, near what slides, detail
    [branch] if (place.z == 0) {
        chosenOut[id.xy] = float4(0, 0.5, 0, 0);
        return;
    }
    const float2 inv = 1 / videoSize, p = (id.xy + 0.5) / gridSize * videoSize, slide = asfloat(plane.Load2(84)), pa = p - slide * phase, pb = p + slide * (1 - phase);
    const bool inA = all(pa > 0 && pa < videoSize), inB = all(pb > 0 && pb < videoSize);
    const float4 here = layers.Load(int3(id.xy, 0)), la = layers.SampleLevel(linearClamp, pa * inv, 0), lb = layers.SampleLevel(linearClamp, pb * inv, 0);
    const float4 fixed = bars.Load(int3(id.xy, 0)), fixedA = bars.SampleLevel(linearClamp, pa * inv, 0), fixedB = bars.SampleLevel(linearClamp, pb * inv, 0);
    const float title = saturate(fixed.y * 2 - 0.5), bar = fixed.z;
    // Can it be seen sliding, from either frame? Not if there's a title or a bar.
    const float2 clear = float2(inA * (1 - max(saturate(fixedA.x * 2 - 0.3), fixedA.z)), inB * (1 - max(saturate(fixedB.x * 2 - 0.3), fixedB.z)));
    const float2 goes = float2(max(la.x, la.y) * inA, max(lb.x, lb.y) * inB);
    const float2 may = max(max(goes, float2(la.w, lb.w)), max(float2(fixedA.w, fixedB.w), 0.05)) * clear;
    // How well does sliding explain both frames, right here? Thin letters never
    // match exactly, so compared to the detail there is.
    float slides = 0, lo = 1, hi = 0;
    float2 lights[9], middle = 0, low = 1, high = 0;
    [unroll] for (int k = 0; k < 9; ++k) {
        const float2 o = (int2(k % 3, k / 3) - 1) * 2 * videoSize.y / 1080;
        const float3 a = colorA.SampleLevel(linearClamp, (pa + o) * inv, 0).rgb, b = colorB.SampleLevel(linearClamp, (pb + o) * inv, 0).rgb;
        slides += dot(abs(a - b), 1.0 / 27);
        const float2 light = float2(dot(a, 1.0 / 3), dot(b, 1.0 / 3));
        lo = min(lo, min(light.x, light.y));
        hi = max(hi, max(light.x, light.y));
        lights[k] = light;
        middle += light / 9;
        low = min(low, light);
        high = max(high, light);
    }
    // A page that fades in: the same detail, only stronger. Neither frame knows better then.
    float unlike = 0;
    const float2 range = high - low + 0.004;
    [unroll] for (int n = 0; n < 9; ++n) {
        const float2 at = (lights[n] - middle) / range;
        unlike += abs(at.x - at.y) / 9;
    }
    const float fades = (1 - smoothstep(0.1, 0.2, unlike)) * saturate(min(range.x, range.y) * 40 - 0.5) * (inA && inB);
    const float moving = 1 - smoothstep(0.12, 0.24, (slides - 0.012) / (hi - lo + 0.05));
    const float standing = max(1 - smoothstep(0.12, 0.24, (here.z / 4 - 0.012) / (place.w + 0.05)), title);
    // Both do: it's plain, or something passes there. Titles are in front, else what slides is.
    const float member = saturate(max(goes.x, goes.y) * 2 - 0.5);
    // Neither, or only one frame has it: it's new, or on its way out of sight.
    const float block = saturate(max(clear.x, clear.y) * 2 - 0.5), lone = saturate(abs(may.x - may.y) * 2 - 0.5);
    const float moves = (1 - max(title, bar)) * (inA && inB ? lerp(lerp(block, lone * fixed.w, standing), lerp(1, member, standing), moving) : max(lone, block * (1 - standing)));
    const float2 seen = float2(inA * (max(may.x, max(moving, fades)) + 1e-4), inB * (max(may.y, max(moving, fades)) + 1e-4));
    chosenOut[id.xy] = float4(moves, seen.y / (seen.x + seen.y + 1e-5), place.z, fades * (1 - moving));
}

// A few spots that differ from all around them are mistakes.
[numthreads(8, 8, 1)] void CSSmooth(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize)) || plane.Load(80) != SLIDES || plane.Load(132) == 0) return;
    const int2 p = int2(id.xy), last = int2(gridSize) - 1;
    float2 sum = 0, wide = 0;
    [loop] for (int i = 0; i < 25; ++i) {
        const int2 o = int2(i % 5, i / 5) - 2;
        const float weight = (3 - abs(o.x)) * (3 - abs(o.y)) / 81.0;
        sum += chosenIn.Load(int3(clamp(p + o, int2(0, 0), last), 0)).xy * weight;
        wide += chosenIn.Load(int3(clamp(p + o * 3, int2(0, 0), last), 0)).yw * weight;
    }
    // In a page that fades every spot differs, so there a few more have to agree.
    chosenOut[id.xy] = float4(smoothstep(0.35, 0.65, sum.x), lerp(sum.y, wide.x, smoothstep(0.1, 0.25, wide.y)), chosenIn.Load(int3(p, 0)).z, 0);
}

float4 Menu(float2 p, int3 ip, float2 slide) {
    const float2 inv = 1 / videoSize, pa = p - slide * phase, pb = p + slide * (1 - phase);
    const float4 chosen = layers.SampleLevel(linearClamp, p * inv, 0);
    [branch] if (chosen.z == 0) return 0;
    const float3 still = Either(colorA.Load(ip).rgb, colorB.Load(ip).rgb, 1, 1);
    [branch] if (chosen.x == 0) return float4(still, chosen.z);
    const float3 moved = Either(Crisp(colorA, pa), Crisp(colorB, pb), 1 - chosen.y, chosen.y);
    return float4(lerp(still, moved, chosen.x), chosen.z);
}

Pair PSWarp(VSOut i) {
    float2 p = i.pos.xy;
    int3 ip = int3(p, 0);
    float4 menu = 0;
    const uint kind = plane.Load(80);
    [branch] if ((flags & F_MENU) && kind != NO_MENU && plane.Load(132) > 0) {
        const uint2 total = plane.Load2(92);
        if (kind == SLIDES && total.x > asfloat(plane.Load(112)) * total.y) menu = Menu(p, ip, asfloat(plane.Load2(84)));
        else menu = float4(Either(colorA.Load(ip).rgb, colorB.Load(ip).rgb, 1, 1), 1);  // replaced, or it leapt too far
        if (menu.a > 0.999) return Same(menu.rgb);
    }
    // A cut between scenes: nothing sensible lies in between, so don't invent it.
    float n = max(1.0, float(stats.Load(8)));
    if (stats.Load(4) / n > 0.65 && stats.Load(0) / n > 0.03) return Same(lerp(colorA.Load(ip).rgb, menu.rgb, menu.a));

    // Something small jumps in a picture that otherwise stands still, like the
    // highlight in a menu. Two half pictures of it look like a smear; the
    // nearest real frame is just crisp.
    float moving = stats.Load(12), unsure = stats.Load(16);
    if (moving < n / 255 * kCalm && unsure > moving * kUnsure) return Same(lerp(phase < 0.5 ? colorA.Load(ip).rgb : colorB.Load(ip).rgb, menu.rgb, menu.a));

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

    float3 a, b;
    float lean, sight = 0;
    [branch] if (all(hi - lo < 1.5 * videoSize.y / 1080)) {
        // Everything around here moves together.
        float4 mv = m[0] * w[0] + m[1] * w[1] + m[2] * w[2] + m[3] * w[3];
        float2 pa = p - mv.xy * phase, pb = p + mv.xy * (1 - phase);
        [branch] if (flags & F_FAST) {
            a = colorA.SampleLevel(linearClamp, pa / videoSize, 0).rgb;
            b = colorB.SampleLevel(linearClamp, pb / videoSize, 0).rgb;
        } else {
            a = Crisp(colorA, pa);
            b = Crisp(colorB, pb);
        }
        // Sliding straight and as one, like a page in a menu: then it's certain.
        const float2 bends = hi - lo, way = abs(mv.xy) * 1080 / videoSize.y;
        if (max(bends.x, bends.y) < 0.1 * videoSize.y / 1080 && min(way.x, way.y) < 0.25) UseInside(pa, pb, mv.xy, a, b);
        float2 seen = mv.zw * float2(Visible(pa, mv.xy), Visible(pb, mv.xy));
        lean = Lean(seen);
        sight = max(seen.x, seen.y);
    } else {
        // A motion edge runs through: let the neighbours vote, trusting the ones
        // whose two frames agree on this exact pixel. Reaching out a few cells
        // turns seams between guesses into soft transitions.
        float total = 1e-5;
        a = b = lean = 0;
        const int votes = flags & F_FAST ? 4 : 20;
        [loop] for (k = 0; k < votes; ++k) {
            int2 at = g0 + int2(k & 1, (k >> 1) & 1);
            float near = abs(1 - (k & 1) - f.x) * abs(1 - ((k >> 1) & 1) - f.y) + 0.02;
            if (k >= 4) {
                at = int2(floor(g + 0.5)) + kDir8[k & 7] * (k < 12 ? 2 : 4);
                near = k < 12 ? 0.05 : 0.05 * 0.5;
            }
            float4 v = flowMid.Load(int3(clamp(at, int2(0, 0), maxC), 0));
            float2 pa = p - v.xy * phase, pb = p + v.xy * (1 - phase);
            float3 fromA = colorA.SampleLevel(linearClamp, pa / videoSize, 0).rgb;
            float3 fromB = colorB.SampleLevel(linearClamp, pb / videoSize, 0).rgb;
            float2 seen = v.zw * float2(Visible(pa, v.xy), Visible(pb, v.xy));
            float d = dot(abs(fromA - fromB), 1.0 / 3), both = min(v.z, v.w);
            float weight = near * exp(-d * both * 4) * (max(v.z, v.w) + 0.02);
            a += fromA * weight;
            b += fromB * weight;
            lean += Lean(seen) * weight;
            total += weight;
            if (k < 4) sight += (near - 0.02) * max(seen.x, seen.y);  // changes gradually: the soft mix below has no steps
        }
        a /= total;
        b /= total;
        lean /= total;
    }

    float3 sa = colorA.Load(ip).rgb, sb = colorB.Load(ip).rgb;
    // Replaced at once: the nearest real frame, not a mix. Where the rest slides,
    // moved along with it.
    float2 replaced = 0;
    [unroll] for (k = 0; k < 4; ++k) replaced += w[k] * saturate(min(m[k].z, m[k].w) - 1) * (all(m[k].xy == 0) ? float2(1, 0) : float2(0, 1));
    float3 nearest = phase < 0.5 ? a : b;
    a = lerp(a, nearest, replaced.y);
    b = lerp(b, nearest, replaced.y);
    nearest = phase < 0.5 ? sa : sb;
    a = lerp(a, nearest, replaced.x);
    b = lerp(b, nearest, replaced.x);

    // HUD, text, crosshairs: a detailed pixel that is identical in both frames
    // isn't moving, whatever happens behind it.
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
        still *= saturate(detail * 12.0 - 0.3) * saturate(1.5 - change * 8.0);
        a = lerp(a, sa, still);
        b = lerp(b, sa, still);
    }
    // Nobody knows what's here: a soft mix is less conspicuous than a wrong copy.
    float3 soft = lerp(sa, sb, phase);
    float lost = max(Cover(p).x, saturate(1 - sight * 10));
    a = lerp(lerp(a, soft, lost), menu.rgb, menu.a);
    b = lerp(lerp(b, soft, lost), menu.rgb, menu.a);
    Pair o = {float4(a, lean), float4(b, sight)};
    return o;
}

// Where the two disagree, one of them is usually wrong: a hand that wasn't found,
// scraps of what's behind. Which one shows in the picture itself, so a small
// network looks at both and decides, per 4x4 pixels. Trained for this app on
// recorded games, with the real frame in between as the answer; the weights are in
// framegen_weights.h.
Texture2D<float4> pairA : register(t0);
Texture2D<float4> pairB : register(t1);

// In groups of 4 channels: 16 go in, the layers between have 8.
#ifdef FIRST
#define GROUPS_IN 4
#else
#define GROUPS_IN 2
#endif
Texture2D<float4> feature[GROUPS_IN] : register(t4);
RWTexture2D<float4> featureOut[4] : register(u0);
RWTexture2D<float> leanOut : register(u0);

[numthreads(8, 8, 1)] void CSLook(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    // 3x3 averages of 2x2 pixels: four are ours, the others show what changes to
    // the right and below.
    float4 a[9], b[9];
    int i;
    [unroll] for (i = 0; i < 9; ++i) {
        float2 uv = (id.xy + 0.25 + 0.5 * float2(i % 3, i / 3)) / gridSize;
        a[i] = pairA.SampleLevel(linearClamp, uv, 0);
        b[i] = pairB.SampleLevel(linearClamp, uv, 0);
    }
    float4 meanA = 0, meanB = 0;
    float apart = 0, detailA = 0, detailB = 0;
    [unroll] for (i = 0; i < 4; ++i) {
        int k = (i & 1) + (i >> 1) * 3;
        meanA += a[k] * 0.25;
        meanB += b[k] * 0.25;
        float3 d = a[k].rgb - b[k].rgb;
        apart += dot(d, d);
        detailA += abs(dot(a[k + 1].rgb - a[k].rgb, 1)) + abs(dot(a[k + 3].rgb - a[k].rgb, 1));
        detailB += abs(dot(b[k + 1].rgb - b[k].rgb, 1)) + abs(dot(b[k + 3].rgb - b[k].rgb, 1));
    }
    float4 m = flowMid.Load(int3(id.xy, 0));
    float bend = 0;
    [unroll] for (i = 0; i < 4; ++i)
        bend += dot(abs(m.xy - flowMid.Load(int3(clamp(int2(id.xy) + kDir8[i], int2(0, 0), int2(gridSize) - 1), 0)).xy), 1);
    float unit = 1080 / videoSize.y;
    featureOut[0][id.xy] = float4(meanA.bgr - 0.5, meanB.b - 0.5);
    featureOut[1][id.xy] = float4(meanB.gr - 0.5, sqrt(apart / 12) * 255 / 64, meanA.a - 0.5);
    featureOut[2][id.xy] = float4(meanB.a, float2(detailA, detailB) / 12 * 255 / 32, saturate(m.z) - 0.5);
    featureOut[3][id.xy] = float4(saturate(m.w) - 0.5, min(bend * unit, 32) / 16, min(length(m.xy) * unit, 64) / 64, phase - 0.5);
}

// One layer of the network. It looks at 3x3 cells, stride apart.
#ifdef LAST
#define GROUPS_OUT 1
cbuffer Weights : register(b1) {
    float4 bias[GROUPS_OUT];
    float4 weight[9 * GROUPS_IN];
};
#else
#define GROUPS_OUT 2
cbuffer Weights : register(b1) {
    float4 bias[GROUPS_OUT];
    row_major float4x4 weight[9 * GROUPS_IN * GROUPS_OUT];
};
#endif

[numthreads(8, 8, 1)] void CSLean(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gridSize))) return;
    int2 maxC = int2(gridSize) - 1;
    float4 sum[GROUPS_OUT];
    int o;
    [unroll] for (o = 0; o < GROUPS_OUT; ++o) sum[o] = bias[o];
    [unroll] for (int tap = 0; tap < 9; ++tap) {
        int3 c = int3(clamp(int2(id.xy) + (int2(tap % 3, tap / 3) - 1) * int(stride), int2(0, 0), maxC), 0);
        [unroll] for (int g = 0; g < GROUPS_IN; ++g) {
            float4 x = feature[g].Load(c);
#ifdef LAST
            sum[0].x += dot(x, weight[tap * GROUPS_IN + g]);
#else
            [unroll] for (o = 0; o < GROUPS_OUT; ++o) sum[o] += mul(x, weight[(tap * GROUPS_IN + g) * GROUPS_OUT + o]);
#endif
        }
    }
#ifdef LAST
    // The network corrects the first guess rather than starting from nothing.
    float2 uv = (id.xy + 0.5) / gridSize, off = 0.25 / gridSize;
    float guess = 0.25 * (pairA.SampleLevel(linearClamp, uv + off, 0).a + pairA.SampleLevel(linearClamp, uv - off, 0).a +
                          pairA.SampleLevel(linearClamp, uv + float2(off.x, -off.y), 0).a +
                          pairA.SampleLevel(linearClamp, uv + float2(-off.x, off.y), 0).a);
    guess = clamp(guess, 0.02, 0.98);
    leanOut[id.xy] = 1 / (1 + exp(-sum[0].x) * (1 - guess) / guess);
#else
    [unroll] for (o = 0; o < GROUPS_OUT; ++o) featureOut[o][id.xy] = max(sum[o], sum[o] * 0.1);
#endif
}

Texture2D<float> leanMap : register(t2);

float4 PSBlend(VSOut i) : SV_Target {
    float4 a = pairA.Load(int3(i.pos.xy, 0)), b = pairB.Load(int3(i.pos.xy, 0));
    float lean = flags & F_FAST ? a.a : leanMap.SampleLevel(linearClamp, i.pos.xy / videoSize, 0);
    return float4(lerp(a.rgb, b.rgb, lean), 1);
}
