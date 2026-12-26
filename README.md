# CapView

Play your Switch (or any console) on your PC through a USB capture card: plug in,
open, play. A simple, low-latency replacement for fiddling with OBS.

## Download

1. Grab the latest **`CapView-x.x.x.zip`** from [Releases](https://github.com/VashuChogada/CapView/releases/latest).
2. Unzip and run **`CapView.exe`**. No install needed.
3. If Windows says *"Windows protected your PC"*, click **More info → Run anyway**.

Needs Windows 10 or 11 (64-bit).

## Use

Move the mouse to show the controls. Hover any button to see what it does.

| | |
|---|---|
| Fullscreen | Double-click |
| Volume | Scroll wheel (up to 200%) |
| Mute | `M` |
| Smooth motion | `G` (frame generation, see below) |
| Screenshot | `S` (saved to Pictures › CapView) |
| Record | `R` to start and stop (saved to Videos › CapView) |
| Settings | Right-click |

Settings let you pick the video/audio source, quality, and scaling.

## Picture quality

Right-click › **Scaling**:

- **AI**: a small neural network cleans up what cheap USB capture cards do to the
  picture (blocks, noise, halos, smeared colors) while enlarging it. Uses more GPU;
  if yours is too slow, CapView falls back to Enhanced by itself. **AI resolution**
  sets its output: match the window (best), 1080p, 1440p or 4K.
  Fine texture like road grain is kept.
- **Enhanced**: cleaner edges and sharpening for very little GPU. Best for good cards.

**Sharpness** adjusts both, or use the `[` and `]` keys.

Many cheap cards (MacroSilicon chips, sold under countless names) boost contrast and
color by themselves and mislabel their colors, so games look too bright and neon.
CapView switches that off while it runs, so you get the console's real colors.

## Smooth motion

Press `G` and CapView generates extra frames to match your monitor: a 60 fps game
plays at 120, 144, 165… fps. 30 fps games are detected and smoothed too, even on a
60 Hz monitor.

- Works on any graphics card with DirectX 11 (NVIDIA, AMD, Intel). Nothing to set up:
  it adapts to your monitor, the game's frame rate, and how fast your GPU is.
- Combined with AI scaling, generated frames are made from the cleaned-up picture.
- It needs the next real frame before it can draw the ones in between, so the picture
  runs about 19 ms later for 60 fps games and 35 ms for 30 fps games, plus one
  monitor refresh with AI scaling. Sound is delayed to match. Leave it off when every
  millisecond counts.
- With several monitors, it follows the one CapView is on.
- Press `I` to see what it's doing.

## Recording

Press `R` to record and `R` again to stop. The file holds exactly what the capture card
sent, picture and sound, so nothing is lost and your PC hardly notices. Smooth motion,
scaling and the controls are not in it. It takes about 1.3 GB per minute at 1080p60;
recording stops by itself when the drive is almost full. Files are `.mkv`: open them
with VLC or edit them in most video editors. Cards that send uncompressed video can't
be recorded yet.

## Build it yourself

Install Visual Studio with the **Desktop development with C++** workload, then run `build.bat`.

To publish a new version: bump `src/version.h`, commit, then push a matching tag
(`git tag v0.3.0 && git push origin v0.3.0`). GitHub builds it and creates the release.

## License

[MIT](LICENSE): free to use, modify and share.
