# Helping out with CapView

Thanks for checking out CapView! It's a small project, and I'm always open to suggestions.

If you find a bug, [open an issue](https://github.com/VashuChogada/CapView/issues) and let me know which capture card and graphics card you're using. If you're thinking about making a bigger change to the app, please open an issue first so we can talk it through before you spend too much time on it.

The two models are where I'd appreciate the most help, so that's what the rest of this page covers.

## The two models

CapView uses two neural networks, both small enough to train at home on a regular PC.

**AI scaling** cleans up the blockiness and noise you get from cheaper capture cards and doubles the resolution of the image. It has 10,320 weights, stored in `src/neural_weights.h`.

**Smooth motion** generates the extra frames. Regular shader code estimates how things move, and the network decides which of the two frames to trust for each small region of the image. It has 1,820 weights, stored in `src/framegen_weights.h`.

Both could use some work. Smooth motion still smears during fast camera turns and sword swings, and AI scaling tends to lose some of the finer texture.

## Getting set up

You'll need Windows, a graphics card that supports DirectX 11, and the following:

- Visual Studio with the "Desktop development with C++" workload
- Python 3.10 or newer
- [FFmpeg](https://ffmpeg.org/download.html) (only if you're using your own recordings)

From the CapView folder, run:

```
pip install -r training/requirements.txt
```

## Training

To continue training the existing AI scaling model for 20 minutes:

```
python training/train_scaling.py --continue --minutes 20
```

The first run takes a few extra minutes while the script generates its training images. If you'd rather train from scratch, leave out `--continue --minutes 20`. A full run takes about two hours.

For smooth motion:

```
python training/train_smooth.py --continue
```

This model also trains on generated scenes, but there's only so much those can cover. If you have any 60 fps gameplay recordings, you can point the script at the folder containing them. The ones CapView makes when you press `R` work well.

```
python training/train_smooth.py --continue --recordings "D:\My recordings"
```

Both scripts write directly to their weight files. Run `build.bat` afterwards to try out your new model in CapView.

If you want to go back to the original weights, run the one you need:

```
git checkout src/neural_weights.h
git checkout src/framegen_weights.h
```

Feel free to change the training scripts or use your own approach entirely. As long as the resulting weights still fit the shader, you're good to go. The test below checks for that.

## Testing your model

```
python training/score.py
```

This runs your model and the current one through the same shaders CapView uses, compares them on the same images, and prints a table of results. It also saves images showing where the two differ the most, so you can see what actually changed.

If you can, add `--recordings "D:\My recordings"` to test on real games too. A model can score well on generated scenes and still look worse in an actual game.

## Sending it in

Please keep your pull request limited to the weight file. If you've improved the training scripts too, send those in a separate pull request.

In the description, let me know:

- What you changed and why.
- What you trained the model on.
- That you have the right to use that material, and that you're happy to share the model under CapView's [MIT license](LICENSE).

Please don't commit gameplay recordings or screenshots to the repository. Keep those local.

## What happens next

1. GitHub runs the same test on its generated scenes. If this is your first pull request here, I'll need to approve the run. You can find the results under the **Model test** check. If the new model is clearly worse at anything, the check fails and the table shows you where.
2. I'll test the model on my own recordings and on generated images nobody has trained on. I'll also check that it isn't slower.
3. I'll spend some time playing games with it. Some issues are obvious when you're playing but barely show up in the scores, so how it looks in-game matters most to me.

If I decide against merging your changes, I'll explain why. I'm still interested in seeing models that improve one thing at the expense of another, even if they don't end up in CapView.
