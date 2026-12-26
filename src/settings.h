#pragma once
#include "common.h"

// Persisted in %APPDATA%\CapView\settings.ini
struct Settings {
    std::wstring videoDevice;  // L"" = automatic
    std::wstring modeKey;      // L"" = automatic, else VideoMode::Key ("1920x1080@60/1")
    std::wstring audioDevice;  // L"" = automatic, L"off" = no audio
    float volume = 1.0f;
    bool muted = false;
    bool keepAspect = true;
    bool alwaysOnTop = false;
    bool allowTearing = false;
    bool fullscreen = false;
    bool showStats = false;
    bool smoothMotion = false;  // frame generation
    int scaling = 0;  // Scaling: 0 sharp, 1 smooth, 2 pixel, 3 enhanced, 4 AI
    int sharpness = 70;         // percent, for enhanced and AI scaling
    int aiHeight = 0;           // AI scaling output: 0 = match the window, else 1080, 1440 or 2160 lines
    bool hasWindow = false;
    RECT window{};
    bool maximized = false;

    void Load();
    void Save() const;
};
