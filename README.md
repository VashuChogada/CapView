# CapView

CapView shows your Switch (or any other console) on your PC through a USB capture card.
I made it because I just wanted to play in a window without setting up OBS every time.
Plug the card in, open the app, and the game is there.

## Download

Get the latest zip from the [releases page](https://github.com/VashuChogada/CapView/releases/latest),
unzip it and run `CapView.exe`. There's nothing to install. You need 64-bit Windows 10 or 11.

The app isn't signed, so Windows may say "Windows protected your PC" the first time.
Click "More info", then "Run anyway".

## Controls

Move the mouse to bring up the control bar.

| | |
|---|---|
| Double-click | Fullscreen |
| Scroll wheel | Volume, up to 200% |
| `M` | Mute |
| `G` | Smooth motion on/off |
| `S` | Screenshot, saved in Pictures\CapView |
| `R` | Start/stop recording, saved in Videos\CapView |
| `[` and `]` | Sharpness |
| `I` | Show stats |
| Right-click | Settings: video and audio source, quality, scaling |

## Scaling

There are two better scaling modes under right-click > Scaling.

Enhanced sharpens the picture and cleans up edges. It hardly uses the GPU, and it's the
one to pick if your card already has a good picture.

AI runs a small neural network that removes the blocks, noise and smeared colors you get
from cheap USB cards. It needs more GPU, and CapView goes back to Enhanced if yours can't
keep up. You can set its output to 1080p, 1440p, 4K or the size of the window, which looks best.

A lot of cheap cards (the ones with MacroSilicon chips) also crank up contrast and color on
their own. CapView turns that off while it's running, so the colors match the console.

## Smooth motion

Press `G` to fill in extra frames up to your monitor's refresh rate, so a 60 fps game runs at
120, 144, 165 or whatever your monitor does. 30 fps games work too, even on a 60 Hz monitor.
Any graphics card with DirectX 11 should do.

The catch is delay. CapView has to wait for the next real frame before it can draw the ones in
between, which adds about 19 ms in 60 fps games and 35 ms in 30 fps games, plus one monitor
refresh if AI scaling is on. The sound is delayed to match. Turn it off for anything where
timing really matters.

You'll still see some smearing in very fast turns and sword swings.

## Recording

Recordings are exactly what the capture card sent, without smooth motion, scaling or the
control bar. They're `.mkv` files of about 1.3 GB per minute at 1080p60, and VLC plays them.
Recording stops on its own when the drive is almost full.

Cards that send uncompressed video can't be recorded yet.

## Building

Install Visual Studio with the "Desktop development with C++" workload and run `build.bat`.

For a new release, change the version in `src/version.h`, commit, and push a matching tag
such as `v0.3.0`. GitHub builds it and puts up the release.

## Helping out

AI scaling and smooth motion each use a small neural network that you can train on a normal PC.
If you'd like to try and beat the current ones, [CONTRIBUTING.md](CONTRIBUTING.md) explains how.

## License

[MIT](LICENSE)
