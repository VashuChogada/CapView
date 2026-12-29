#pragma once
#include <string>
#include <vector>

// The auto-hiding control bar. Layout lives here so the window (hit-testing)
// and the renderer (drawing) always agree on where every button is.

// Volume runs 0..kMaxVolume; above 1.0 the audio bridge boosts the samples.
constexpr float kMaxVolume = 2.0f;

enum class UiId { None, Mute, Volume, Screenshot, Record, Smooth, Stats, Pin, Settings, Fullscreen };

struct RectF {
    float l = 0, t = 0, r = 0, b = 0;
    bool Contains(float x, float y) const { return x >= l && x < r && y >= t && y < b; }
    float W() const { return r - l; }
    float H() const { return b - t; }
};

struct UiItem {
    UiId id;
    RectF rect;
};

struct UiLayout {
    RectF bar;
    std::vector<UiItem> items;
    std::vector<float> dividers;  // x of the lines between groups
    RectF track;  // volume slider track, inside the Volume item
};

// What the renderer needs to draw the bar and stats panel.
struct UiState {
    bool barVisible = true;
    UiId hover = UiId::None, pressed = UiId::None;
    bool muted = false, fullscreen = false, onTop = false, stats = false, smooth = false;
    bool recording = false;
    std::wstring recordText;  // how long and how big, while recording
    float volume = 1.0f;
    std::wstring statsText;
};

UiLayout LayoutBar(float width, float height, float scale);
UiId HitTest(const UiLayout& layout, float x, float y);
std::wstring Tooltip(UiId id, const UiState& s);
float VolumeAt(const UiLayout& layout, float x);
