#include "common.h"
#include "video.h"
#include "audio.h"
#include "renderer.h"
#include "settings.h"
#include "ui.h"
#include <mfapi.h>
#include <dwmapi.h>
#include <shellapi.h>
#include <windowsx.h>
#include <algorithm>
#include <cmath>

enum : UINT { WM_APP_VIDEO = WM_APP + 1, WM_APP_AUDIO };

enum : UINT {
    ID_VIDEO_AUTO = 100,
    ID_MODE_AUTO,
    ID_AUDIO_AUTO,
    ID_AUDIO_OFF,
    ID_SCALE_SHARP,
    ID_SCALE_SMOOTH,
    ID_SCALE_PIXEL,
    ID_SCALE_ENHANCED,
    ID_SCALE_AI,
    ID_AI_WINDOW,
    ID_AI_1080,
    ID_AI_1440,
    ID_AI_2160,
    ID_SMOOTH,
    ID_RECORD,
    ID_OPEN_RECORDINGS,
    ID_ASPECT,
    ID_TEARING,
    ID_OPEN_SCREENSHOTS,
    ID_OPEN_LOG,
    ID_EXIT,
    ID_SHARP_BASE = 500,  // + percent
    ID_VIDEO_BASE = 1000,
    ID_MODE_BASE = 2000,
    ID_AUDIO_BASE = 3000,
};

static const UINT_PTR kUiTimer = 1;
static const ULONGLONG kIdleMs = 2500;  // hide the bar and cursor after this long without mouse movement

static HWND g_hwnd;
static Settings g_set;
static Recorder g_recorder;  // outlives the two that feed it
static VideoCapture g_video;
static AudioBridge g_audio;
static Renderer g_renderer;
static bool g_fullscreen = false, g_closing = false;
static WINDOWPLACEMENT g_windowedPlacement = {sizeof(WINDOWPLACEMENT)};

// Control bar / mouse state.
static UiState g_ui;
static bool g_videoRunning = false, g_menuOpen = false, g_dragging = false, g_tracking = false;
static bool g_cursorHidden = false;
static ULONGLONG g_lastMouseMove = 0;
static POINT g_lastMousePos = {-1, -1};

// ---------------------------------------------------------------- helpers

static float DpiScale() { return std::max(1.0f, GetDpiForWindow(g_hwnd) / 96.0f); }

static UiLayout CurrentLayout() {
    RECT rc;
    GetClientRect(g_hwnd, &rc);
    return LayoutBar(float(rc.right), float(rc.bottom), DpiScale());
}

static void PushOptions() {
    g_renderer.SetOptions(g_set.keepAspect, g_set.allowTearing, Scaling(g_set.scaling), g_set.sharpness / 100.0f,
                          g_set.aiHeight, g_set.smoothMotion);
}

static void PushUi() {
    g_ui.muted = g_set.muted;
    g_ui.volume = g_set.volume;
    g_ui.fullscreen = g_fullscreen;
    g_ui.onTop = g_set.alwaysOnTop;
    g_ui.stats = g_set.showStats;
    g_ui.smooth = g_set.smoothMotion;
    g_renderer.SetUi(g_ui);
}

static bool CursorInClient() {
    POINT pt;
    GetCursorPos(&pt);
    if (WindowFromPoint(pt) != g_hwnd) return false;
    RECT rc;
    GetClientRect(g_hwnd, &rc);
    ScreenToClient(g_hwnd, &pt);
    return PtInRect(&rc, pt) != FALSE;
}

// The bar stays up while there's no picture, while the mouse is moving or on
// it, and while a menu is open; otherwise it (and the cursor) fade away.
static void RefreshBar() {
    const bool want = !g_videoRunning || g_menuOpen || g_dragging || g_ui.hover != UiId::None ||
                      GetTickCount64() - g_lastMouseMove < kIdleMs;
    if (want != g_ui.barVisible) {
        g_ui.barVisible = want;
        PushUi();
    }
    const bool hide = !want && CursorInClient() && GetForegroundWindow() == g_hwnd;
    if (hide != g_cursorHidden) {
        g_cursorHidden = hide;
        SetCursor(hide ? nullptr : LoadCursorW(nullptr, IDC_ARROW));
    }
}

// ---------------------------------------------------------------- actions

static void ApplyTopmost() {
    SetWindowPos(g_hwnd, g_set.alwaysOnTop ? HWND_TOPMOST : HWND_NOTOPMOST, 0, 0, 0, 0,
                 SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
}

static void SetFullscreen(bool on) {
    if (on == g_fullscreen) return;
    DWORD style = GetWindowLongW(g_hwnd, GWL_STYLE);
    if (on) {
        GetWindowPlacement(g_hwnd, &g_windowedPlacement);
        MONITORINFO mi = {sizeof(mi)};
        GetMonitorInfoW(MonitorFromWindow(g_hwnd, MONITOR_DEFAULTTONEAREST), &mi);
        SetWindowLongW(g_hwnd, GWL_STYLE, (style & ~WS_OVERLAPPEDWINDOW) | WS_POPUP);
        SetWindowPos(g_hwnd, HWND_TOP, mi.rcMonitor.left, mi.rcMonitor.top, mi.rcMonitor.right - mi.rcMonitor.left,
                     mi.rcMonitor.bottom - mi.rcMonitor.top, SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
    } else {
        SetWindowLongW(g_hwnd, GWL_STYLE, (style & ~WS_POPUP) | WS_OVERLAPPEDWINDOW);
        SetWindowPlacement(g_hwnd, &g_windowedPlacement);
        SetWindowPos(g_hwnd, nullptr, 0, 0, 0, 0,
                     SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
    }
    g_fullscreen = g_set.fullscreen = on;
    ApplyTopmost();
    PushUi();
}

static void SetVolume(float v, bool osd) {
    g_set.volume = std::clamp(std::round(v * 100.0f) / 100.0f, 0.0f, kMaxVolume);
    g_set.muted = false;
    g_audio.SetVolume(g_set.volume);
    g_audio.SetMute(false);
    if (osd) g_renderer.ShowOsd(L"Volume " + std::to_wstring(int(std::lround(g_set.volume * 100))) + L"%");
    PushUi();
}

static void ToggleMute() {
    g_set.muted = !g_set.muted;
    g_audio.SetMute(g_set.muted);
    g_renderer.ShowOsd(g_set.muted ? L"Muted" : L"Sound on");
    PushUi();
}

static void ToggleTopmost() {
    g_set.alwaysOnTop = !g_set.alwaysOnTop;
    ApplyTopmost();
    g_renderer.ShowOsd(g_set.alwaysOnTop ? L"Keeping CapView on top" : L"Normal window");
    PushUi();
}

static void ToggleStats() {
    g_set.showStats = !g_set.showStats;
    PushUi();
}

static void ToggleSmooth() {
    g_set.smoothMotion = !g_set.smoothMotion;
    g_renderer.ShowOsd(g_set.smoothMotion ? L"Smooth motion on" : L"Smooth motion off");
    PushOptions();
    PushUi();
}

// Shows how the recording is doing.
static void UpdateRecording() {
    const Recorder::Status r = g_recorder.GetStatus();
    wchar_t text[64] = L"";
    if (r.on) swprintf_s(text, L"%d:%02d  ·  %.1f GB", int(r.seconds) / 60, int(r.seconds) % 60, r.bytes / double(1 << 30));
    if (r.on == g_ui.recording && g_ui.recordText == text) return;
    g_ui.recording = r.on;
    g_ui.recordText = text;
    PushUi();
}

static void ToggleRecording() {
    if (g_recorder.GetStatus().on) {
        g_recorder.Stop(false);  // says so itself when the file is finished
    } else if (!g_videoRunning) {
        g_renderer.ShowOsd(L"Nothing to record yet");
    } else if (!g_video.GetStatus().recordable) {
        g_renderer.ShowOsd(L"Can't record: this card sends uncompressed video");
    } else {
        g_recorder.Start(RecordingDir() + TimedName() + L".mkv", [](const std::wstring& m) { g_renderer.ShowOsd(m); });
        g_renderer.ShowOsd(L"Recording  (R to stop)");
    }
    UpdateRecording();
}

static void SetSharpness(int percent) {
    g_set.sharpness = std::clamp(percent, 0, 100);
    g_renderer.ShowOsd(g_set.scaling >= 3 ? L"Sharpness " + std::to_wstring(g_set.sharpness) + L"%"
                                          : L"Sharpness needs Enhanced or AI scaling");
    PushOptions();
}

static void ToggleAspect() {
    g_set.keepAspect = !g_set.keepAspect;
    PushOptions();
    g_renderer.ShowOsd(g_set.keepAspect ? L"Keep aspect ratio" : L"Stretch to window");
}

// ---------------------------------------------------------------- status

static void UpdateStatus() {
    const VideoCapture::Status vs = g_video.GetStatus();
    const AudioBridge::Status as = g_audio.GetStatus();
    std::wstring title = L"CapView";
    g_videoRunning = vs.state == VideoState::Running;

    switch (vs.state) {
        case VideoState::Searching:
            g_renderer.ClearVideo();
            g_renderer.SetStatus(L"Waiting for your capture card…",
                                 L"Plug it into a USB port and it'll show up here automatically.");
            break;
        case VideoState::Opening:
        case VideoState::Running:
            g_renderer.SetStatus(L"Connecting to " + vs.device + L"…", L"");
            if (g_videoRunning) {
                title += L"  ·  " + vs.mode.Short();
                g_audio.SetVideoHint(vs.symlink);
            }
            break;
        case VideoState::Busy:
            g_renderer.ClearVideo();
            g_renderer.SetStatus(L"The capture card is busy",
                                 L"Another app (OBS, Discord, a browser tab…) is using it. Close that app and "
                                 L"CapView will connect on its own.");
            break;
        case VideoState::Blocked:
            g_renderer.ClearVideo();
            g_renderer.SetStatus(L"Windows is blocking camera access",
                                 L"Open Settings › Privacy & security › Camera and turn on “Let desktop apps access "
                                 L"your camera”.");
            break;
        case VideoState::Error:
            g_renderer.ClearVideo();
            g_renderer.SetStatus(L"Couldn't open " + vs.device,
                                 L"Retrying… If it keeps failing, try another USB port.");
            break;
    }
    SetWindowTextW(g_hwnd, title.c_str());
    // Controller input goes to the Switch, not the PC, so stop the screen from sleeping.
    SetThreadExecutionState(g_videoRunning ? (ES_CONTINUOUS | ES_DISPLAY_REQUIRED) : ES_CONTINUOUS);

    std::wstring audio = as.state == AudioState::Running ? as.input + L"  →  " + as.output
                         : as.state == AudioState::Off   ? L"off"
                         : as.state == AudioState::Error ? L"error (see log)"
                                                         : L"no audio input found";
    g_ui.statsText = g_videoRunning ? vs.device + L"\n" + vs.mode.Label() + L"  ·  " + vs.mode.Codec() +
                                          (vs.mode.Uncompressed() ? L" (uncompressed)" : L" (compressed)")
                                    : L"No video";
    g_ui.statsText += L"\nAudio: " + audio;
    PushUi();
    RefreshBar();
}

// ---------------------------------------------------------------- settings menu

// Dark menus, to match the rest of the window. Windows has no official switch for
// this; Explorer uses these two uxtheme functions, which only have numbers.
static void UseDarkMenus() {
    using GetVersionFn = LONG(WINAPI*)(OSVERSIONINFOW*);
    auto getVersion = reinterpret_cast<GetVersionFn>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlGetVersion"));
    OSVERSIONINFOW os = {sizeof(os)};
    if (!getVersion || getVersion(&os) != 0 || os.dwBuildNumber < 18362) return;  // Windows 10 1903
    HMODULE theme = LoadLibraryExW(L"uxtheme.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!theme) return;
    auto setAppMode = reinterpret_cast<int(WINAPI*)(int)>(GetProcAddress(theme, MAKEINTRESOURCEA(135)));
    auto flushMenus = reinterpret_cast<void(WINAPI*)()>(GetProcAddress(theme, MAKEINTRESOURCEA(136)));
    if (!setAppMode || !flushMenus) return;
    setAppMode(2);  // always dark
    flushMenus();
}

static void ShowSettingsMenu(int x, int y, bool aboveAnchor) {
    const VideoCapture::Status vs = g_video.GetStatus();
    const AudioBridge::Status as = g_audio.GetStatus();
    const std::vector<DeviceInfo> devices = VideoCapture::Enumerate();
    const std::vector<VideoMode> qualities = VideoCapture::QualityChoices(vs.modes);
    const std::vector<std::wstring> inputs = AudioBridge::EnumInputs();
    auto item = [](HMENU m, UINT id, const std::wstring& text, bool checked) {
        AppendMenuW(m, MF_STRING | (checked ? MF_CHECKED : 0), id, text.c_str());
    };
    // "Automatic" says what it picked.
    auto automatic = [](const std::wstring& picked) {
        return picked.empty() ? std::wstring(L"Automatic") : L"Automatic (" + picked + L")";
    };

    HMENU video = CreatePopupMenu();
    item(video, ID_VIDEO_AUTO, automatic(g_videoRunning && g_set.videoDevice.empty() ? vs.device : L""),
         g_set.videoDevice.empty());
    if (!devices.empty()) AppendMenuW(video, MF_SEPARATOR, 0, nullptr);
    for (size_t i = 0; i < devices.size() && i < 100; ++i)
        item(video, ID_VIDEO_BASE + UINT(i), devices[i].name, g_set.videoDevice == devices[i].name);

    HMENU quality = CreatePopupMenu();
    item(quality, ID_MODE_AUTO, automatic(g_videoRunning && g_set.modeKey.empty() ? vs.mode.Short() : L""),
         g_set.modeKey.empty());
    if (!qualities.empty()) AppendMenuW(quality, MF_SEPARATOR, 0, nullptr);
    for (size_t i = 0; i < qualities.size() && i < 100; ++i)
        item(quality, ID_MODE_BASE + UINT(i), qualities[i].Label(), g_set.modeKey == qualities[i].Key());

    HMENU audio = CreatePopupMenu();
    item(audio, ID_AUDIO_AUTO,
         automatic(as.state == AudioState::Running && g_set.audioDevice.empty() ? as.input : L""),
         g_set.audioDevice.empty());
    item(audio, ID_AUDIO_OFF, L"Off", g_set.audioDevice == L"off");
    if (!inputs.empty()) AppendMenuW(audio, MF_SEPARATOR, 0, nullptr);
    for (size_t i = 0; i < inputs.size() && i < 100; ++i)
        item(audio, ID_AUDIO_BASE + UINT(i), inputs[i], g_set.audioDevice == inputs[i]);

    // Sharpness and output size only show up for the modes that use them.
    HMENU scaling = CreatePopupMenu();
    item(scaling, ID_SCALE_SHARP, L"Sharp", g_set.scaling == 0);
    item(scaling, ID_SCALE_SMOOTH, L"Smooth", g_set.scaling == 1);
    item(scaling, ID_SCALE_PIXEL, L"Pixel perfect", g_set.scaling == 2);
    item(scaling, ID_SCALE_ENHANCED, L"Enhanced", g_set.scaling == 3);
    item(scaling, ID_SCALE_AI, L"AI", g_set.scaling == 4);
    if (g_set.scaling >= 3) {
        AppendMenuW(scaling, MF_SEPARATOR, 0, nullptr);
        HMENU sharp = CreatePopupMenu();
        for (int percent : {0, 30, 50, 70, 85, 100})
            item(sharp, ID_SHARP_BASE + percent, percent ? std::to_wstring(percent) + L"%" : L"Off",
                 g_set.sharpness == percent);
        AppendMenuW(scaling, MF_POPUP, (UINT_PTR)sharp, L"Sharpness");
    }
    if (g_set.scaling == 4) {
        HMENU ai = CreatePopupMenu();
        item(ai, ID_AI_WINDOW, L"Window size", g_set.aiHeight == 0);
        item(ai, ID_AI_1080, L"1080p", g_set.aiHeight == 1080);
        item(ai, ID_AI_1440, L"1440p", g_set.aiHeight == 1440);
        item(ai, ID_AI_2160, L"4K", g_set.aiHeight == 2160);
        AppendMenuW(scaling, MF_POPUP, (UINT_PTR)ai, L"Output size");
    }

    HMENU open = CreatePopupMenu();
    item(open, ID_OPEN_SCREENSHOTS, L"Screenshots", false);
    item(open, ID_OPEN_RECORDINGS, L"Recordings", false);
    item(open, ID_OPEN_LOG, L"Log file", false);

    HMENU menu = CreatePopupMenu();
    AppendMenuW(menu, MF_POPUP, (UINT_PTR)video, L"Video");
    AppendMenuW(menu, MF_POPUP, (UINT_PTR)audio, L"Audio");
    AppendMenuW(menu, MF_POPUP, (UINT_PTR)quality, L"Quality");
    AppendMenuW(menu, MF_POPUP, (UINT_PTR)scaling, L"Scaling");
    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
    item(menu, ID_SMOOTH, L"Smooth motion\tG", g_set.smoothMotion);
    item(menu, ID_ASPECT, L"Keep aspect ratio\tA", g_set.keepAspect);
    item(menu, ID_TEARING, L"Allow tearing", g_set.allowTearing);
    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
    item(menu, ID_RECORD, g_ui.recording ? L"Stop recording\tR" : L"Record\tR", false);
    AppendMenuW(menu, MF_POPUP, (UINT_PTR)open, L"Open");
    item(menu, ID_EXIT, L"Exit", false);

    g_menuOpen = true;
    RefreshBar();
    const UINT flags = TPM_RIGHTBUTTON | TPM_RETURNCMD | TPM_NONOTIFY | (aboveAnchor ? TPM_BOTTOMALIGN : 0);
    const UINT cmd = TrackPopupMenu(menu, flags, x, y, 0, g_hwnd, nullptr);
    DestroyMenu(menu);  // also destroys the submenus
    g_menuOpen = false;
    g_ui.hover = g_ui.pressed = UiId::None;
    g_lastMouseMove = GetTickCount64();
    RefreshBar();
    PushUi();

    if (cmd == ID_VIDEO_AUTO || (cmd >= ID_VIDEO_BASE && cmd < ID_VIDEO_BASE + devices.size())) {
        g_set.videoDevice = cmd == ID_VIDEO_AUTO ? L"" : devices[cmd - ID_VIDEO_BASE].name;
        g_set.modeKey.clear();
        g_video.Select(g_set.videoDevice, g_set.modeKey);
    } else if (cmd == ID_MODE_AUTO || (cmd >= ID_MODE_BASE && cmd < ID_MODE_BASE + qualities.size())) {
        g_set.modeKey = cmd == ID_MODE_AUTO ? L"" : qualities[cmd - ID_MODE_BASE].Key();
        g_video.Select(g_set.videoDevice, g_set.modeKey);
    } else if (cmd == ID_AUDIO_AUTO || cmd == ID_AUDIO_OFF ||
               (cmd >= ID_AUDIO_BASE && cmd < ID_AUDIO_BASE + inputs.size())) {
        g_set.audioDevice = cmd == ID_AUDIO_AUTO ? L"" : cmd == ID_AUDIO_OFF ? L"off" : inputs[cmd - ID_AUDIO_BASE];
        g_audio.SetInput(g_set.audioDevice);
    } else if (cmd >= ID_SCALE_SHARP && cmd <= ID_SCALE_AI) {
        g_set.scaling = int(cmd - ID_SCALE_SHARP);
        PushOptions();
    } else if (cmd >= ID_AI_WINDOW && cmd <= ID_AI_2160) {
        const int heights[] = {0, 1080, 1440, 2160};
        g_set.aiHeight = heights[cmd - ID_AI_WINDOW];
        PushOptions();
    } else if (cmd >= ID_SHARP_BASE && cmd <= ID_SHARP_BASE + 100) {
        SetSharpness(int(cmd - ID_SHARP_BASE));
    } else {
        switch (cmd) {
            case ID_ASPECT: ToggleAspect(); break;
            case ID_SMOOTH: ToggleSmooth(); break;
            case ID_TEARING: g_set.allowTearing = !g_set.allowTearing; PushOptions(); break;
            case ID_OPEN_SCREENSHOTS:
                ShellExecuteW(nullptr, L"open", ScreenshotDir().c_str(), nullptr, nullptr, SW_SHOWNORMAL);
                break;
            case ID_RECORD: ToggleRecording(); break;
            case ID_OPEN_RECORDINGS:
                ShellExecuteW(nullptr, L"open", RecordingDir().c_str(), nullptr, nullptr, SW_SHOWNORMAL);
                break;
            case ID_OPEN_LOG: ShellExecuteW(nullptr, L"open", LogPath().c_str(), nullptr, nullptr, SW_SHOWNORMAL); break;
            case ID_EXIT: PostMessageW(g_hwnd, WM_CLOSE, 0, 0); break;
        }
    }
    if (cmd) g_set.Save();
}

// ---------------------------------------------------------------- mouse

static void Activate(UiId id) {
    switch (id) {
        case UiId::Mute: ToggleMute(); break;
        case UiId::Screenshot: g_renderer.RequestScreenshot(); break;
        case UiId::Record: ToggleRecording(); break;
        case UiId::Smooth: ToggleSmooth(); break;
        case UiId::Stats: ToggleStats(); break;
        case UiId::Pin: ToggleTopmost(); break;
        case UiId::Fullscreen: SetFullscreen(!g_fullscreen); break;
        case UiId::Settings: {
            UiLayout l = CurrentLayout();
            for (auto& item : l.items)
                if (item.id == UiId::Settings) {
                    POINT pt = {LONG(item.rect.l), LONG(l.bar.t - 6 * DpiScale())};
                    ClientToScreen(g_hwnd, &pt);
                    ShowSettingsMenu(pt.x, pt.y, true);
                }
            break;
        }
        default: break;
    }
}

static UiId HitBar(int x, int y) {
    return g_ui.barVisible ? HitTest(CurrentLayout(), float(x), float(y)) : UiId::None;
}

static void OnMouseMove(int x, int y) {
    if (x == g_lastMousePos.x && y == g_lastMousePos.y) return;  // ignore synthetic moves
    g_lastMousePos = {x, y};
    g_lastMouseMove = GetTickCount64();
    if (!g_tracking) {
        TRACKMOUSEEVENT tme = {sizeof(tme), TME_LEAVE, g_hwnd, 0};
        g_tracking = TrackMouseEvent(&tme) != FALSE;
    }
    RefreshBar();
    if (g_dragging) {
        SetVolume(VolumeAt(CurrentLayout(), float(x)), false);
        return;
    }
    const UiId hover = HitBar(x, y);
    if (hover != g_ui.hover) {
        g_ui.hover = hover;
        PushUi();
    }
}

static void OnMouseDown(int x, int y, bool doubleClick) {
    const UiId id = HitBar(x, y);
    if (id == UiId::None) {
        if (doubleClick) SetFullscreen(!g_fullscreen);
        return;
    }
    SetCapture(g_hwnd);
    if (id == UiId::Volume) {
        g_dragging = true;
        SetVolume(VolumeAt(CurrentLayout(), float(x)), false);
    }
    g_ui.pressed = id;
    PushUi();
}

static void OnMouseUp(int x, int y) {
    const UiId pressed = g_ui.pressed;
    g_ui.pressed = UiId::None;
    g_dragging = false;
    if (GetCapture() == g_hwnd) ReleaseCapture();
    PushUi();
    if (pressed != UiId::None && pressed != UiId::Volume && HitBar(x, y) == pressed) Activate(pressed);
}

// ---------------------------------------------------------------- window

static void SaveWindowPlacement() {
    WINDOWPLACEMENT wp = {sizeof(wp)};
    if (g_fullscreen) wp = g_windowedPlacement;
    else GetWindowPlacement(g_hwnd, &wp);
    g_set.window = wp.rcNormalPosition;
    g_set.maximized = wp.showCmd == SW_SHOWMAXIMIZED;
    g_set.hasWindow = true;
}

static bool OnKey(WPARAM key) {
    switch (key) {
        case VK_F11:
        case 'F': SetFullscreen(!g_fullscreen); return true;
        case VK_ESCAPE: SetFullscreen(false); return true;
        case 'M': ToggleMute(); return true;
        case VK_UP: SetVolume(g_set.volume + 0.05f, true); return true;
        case VK_DOWN: SetVolume(g_set.volume - 0.05f, true); return true;
        case 'A': ToggleAspect(); return true;
        case 'T': ToggleTopmost(); return true;
        case 'S': g_renderer.RequestScreenshot(); return true;
        case 'R': ToggleRecording(); return true;
        case 'I': ToggleStats(); return true;
        case 'G': ToggleSmooth(); return true;
        case VK_OEM_4: SetSharpness(g_set.sharpness - 10); return true;  // [
        case VK_OEM_6: SetSharpness(g_set.sharpness + 10); return true;  // ]
    }
    return false;
}

static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_SIZE:
            if (LOWORD(lp) && HIWORD(lp)) g_renderer.Resize();
            return 0;
        case WM_ERASEBKGND:
            return 1;
        case WM_GETMINMAXINFO:
            reinterpret_cast<MINMAXINFO*>(lp)->ptMinTrackSize = {360, 240};
            return 0;
        case WM_DPICHANGED: {
            const RECT* r = reinterpret_cast<const RECT*>(lp);
            SetWindowPos(hwnd, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top,
                         SWP_NOZORDER | SWP_NOACTIVATE);
            return 0;
        }
        case WM_APP_VIDEO:
        case WM_APP_AUDIO:
            UpdateStatus();
            return 0;
        case WM_MOUSEMOVE:
            OnMouseMove(GET_X_LPARAM(lp), GET_Y_LPARAM(lp));
            return 0;
        case WM_MOUSELEAVE:
            g_tracking = false;
            g_lastMousePos = {-1, -1};
            g_lastMouseMove = GetTickCount64() - kIdleMs + 500;  // fade out shortly after leaving
            if (g_ui.hover != UiId::None) {
                g_ui.hover = UiId::None;
                PushUi();
            }
            return 0;
        case WM_LBUTTONDOWN:
        case WM_LBUTTONDBLCLK:
            OnMouseDown(GET_X_LPARAM(lp), GET_Y_LPARAM(lp), msg == WM_LBUTTONDBLCLK);
            return 0;
        case WM_LBUTTONUP:
            OnMouseUp(GET_X_LPARAM(lp), GET_Y_LPARAM(lp));
            return 0;
        case WM_CAPTURECHANGED:
            g_dragging = false;
            return 0;
        case WM_CONTEXTMENU: {
            POINT pt = {GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
            if (pt.x == -1 && pt.y == -1) GetCursorPos(&pt);  // keyboard menu key
            ShowSettingsMenu(pt.x, pt.y, false);
            return 0;
        }
        case WM_MOUSEWHEEL:
            SetVolume(g_set.volume + (GET_WHEEL_DELTA_WPARAM(wp) > 0 ? 0.05f : -0.05f), true);
            return 0;
        case WM_TIMER:
            if (wp == kUiTimer) {
                RefreshBar();
                UpdateRecording();
                g_audio.SetDelay(g_renderer.PictureDelay());
            }
            return 0;
        case WM_SETCURSOR:
            if (LOWORD(lp) == HTCLIENT) {
                SetCursor(g_cursorHidden ? nullptr : LoadCursorW(nullptr, IDC_ARROW));
                return TRUE;
            }
            break;
        case WM_KEYDOWN:
            if (OnKey(wp)) return 0;
            break;
        case WM_SYSKEYDOWN:
            if (wp == VK_RETURN && (HIWORD(lp) & KF_ALTDOWN)) {
                SetFullscreen(!g_fullscreen);
                return 0;
            }
            break;
        case WM_SYSCHAR:
            if (wp == VK_RETURN) return 0;  // no ding on Alt+Enter
            break;
        case WM_CLOSE:
            if (g_closing) return 0;
            g_closing = true;
            SaveWindowPlacement();
            g_set.Save();
            ShowWindow(hwnd, SW_HIDE);
            g_video.Stop();
            g_audio.Stop();
            g_recorder.Stop(true);
            g_renderer.Shutdown();
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int showCmd) {
    // Only one CapView can own the card; a second launch just focuses the first.
    CreateMutexW(nullptr, TRUE, L"CapView.SingleInstance");
    if (GetLastError() == ERROR_ALREADY_EXISTS) {
        if (HWND existing = FindWindowW(L"CapViewWindow", nullptr)) {
            if (IsIconic(existing)) ShowWindow(existing, SW_RESTORE);
            SetForegroundWindow(existing);
        }
        return 0;
    }
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    MFStartup(MF_VERSION);
    LogInit();
    g_set.Load();

    WNDCLASSEXW wc = {sizeof(wc)};
    wc.style = CS_DBLCLKS;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = inst;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)GetStockObject(BLACK_BRUSH);
    wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(1));
    wc.lpszClassName = L"CapViewWindow";
    RegisterClassExW(&wc);

    // Default: a 1280x720 video area centered on the primary monitor.
    RECT rc = {0, 0, 1280, 720};
    AdjustWindowRectExForDpi(&rc, WS_OVERLAPPEDWINDOW, FALSE, 0, GetDpiForSystem());
    const int w = rc.right - rc.left, h = rc.bottom - rc.top;
    g_hwnd = CreateWindowExW(0, wc.lpszClassName, L"CapView", WS_OVERLAPPEDWINDOW,
                             (GetSystemMetrics(SM_CXSCREEN) - w) / 2, (GetSystemMetrics(SM_CYSCREEN) - h) / 2, w, h,
                             nullptr, nullptr, inst, nullptr);
    if (!g_hwnd) return 1;

    // Dark title bar everywhere; on Windows 11 also tint it near-black so it
    // blends into the video (older Windows ignores the color attributes).
    BOOL dark = TRUE;
    COLORREF caption = RGB(14, 14, 16), text = RGB(170, 170, 176);
    DwmSetWindowAttribute(g_hwnd, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark, sizeof(dark));
    DwmSetWindowAttribute(g_hwnd, 34 /* DWMWA_BORDER_COLOR */, &caption, sizeof(caption));
    DwmSetWindowAttribute(g_hwnd, 35 /* DWMWA_CAPTION_COLOR */, &caption, sizeof(caption));
    DwmSetWindowAttribute(g_hwnd, 36 /* DWMWA_TEXT_COLOR */, &text, sizeof(text));
    if (g_set.hasWindow && MonitorFromRect(&g_set.window, MONITOR_DEFAULTTONULL)) {
        WINDOWPLACEMENT wp = {sizeof(wp)};
        wp.rcNormalPosition = g_set.window;
        wp.showCmd = SW_HIDE;
        SetWindowPlacement(g_hwnd, &wp);
    }

    if (!g_renderer.Init(g_hwnd)) {
        MessageBoxW(g_hwnd, L"CapView couldn't start Direct3D on this PC.", L"CapView", MB_ICONERROR);
        return 1;
    }
    UseDarkMenus();
    PushOptions();
    g_renderer.SetStatus(L"Looking for your capture card…", L"");

    g_audio.SetVolume(g_set.volume);
    g_audio.SetMute(g_set.muted);
    g_audio.SetInput(g_set.audioDevice);
    g_audio.Start(&g_recorder, g_hwnd, WM_APP_AUDIO);
    g_video.Select(g_set.videoDevice, g_set.modeKey);
    g_video.Start([](Frame&& f) { g_renderer.SubmitFrame(std::move(f)); }, &g_recorder, g_hwnd, WM_APP_VIDEO);

    ShowWindow(g_hwnd, g_set.maximized ? SW_SHOWMAXIMIZED : showCmd);
    if (g_set.alwaysOnTop) ApplyTopmost();
    if (g_set.fullscreen) SetFullscreen(true);
    g_lastMouseMove = GetTickCount64();  // show the bar for a moment at startup
    SetTimer(g_hwnd, kUiTimer, 200, nullptr);
    UpdateStatus();

    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    SetThreadExecutionState(ES_CONTINUOUS);
    MFShutdown();
    CoUninitialize();
    return 0;
}
