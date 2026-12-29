# Helping out with CapView

Thanks for taking a look! CapView is a small project, and good ideas are welcome.

If you found a bug, [open an issue](https://github.com/VashuChogada/CapView/issues) and tell
me which capture card and graphics card you have. For a bigger change to the app, open an
issue first too, so we can talk it through before you put in the work.

The rest of this page is about the part I'd most like help with: the two models.

## The two models

CapView uses two very small neural networks. Both are small enough to train at home on an
ordinary PC.

**AI scaling** cleans up the blocks and noise that cheap capture cards add, and makes the
picture twice as big. It has 10,320 weights, kept in `src/neural_weights.h`.

**Smooth motion** draws the extra frames. Regular shader code works out how things move, and
the network then decides, for each small piece of the picture, whether to trust the frame
before or the frame after. It has 1,820 weights, kept in `src/framegen_weights.h`.

There's room to do better. Smooth motion still smears on fast turns and sword swings, and AI
scaling loses some fine texture.

## Getting set up

You need Windows, a graphics card with DirectX 11, and:

- Visual Studio with the "Desktop development with C++" workload
- Python 3.10 or newer
- [ffmpeg](https://ffmpeg.org/download.html), only if you want to use your own recordings

Then, in the CapView folder:

```
pip install -r training/requirements.txt
```

## Training

To carry on from the current AI scaling model for 20 minutes:

```
python training/train_scaling.py --continue --minutes 20
```

The first run needs a few extra minutes, because the script draws its own pictures to learn
from. Leave out `--continue --minutes 20` to start from scratch, which takes about two hours.

For smooth motion:

```
python training/train_smooth.py --continue
```

This one also starts with made-up scenes, but real games teach it things those can't. If you
have 60 fps recordings, point it at the folder. The ones CapView makes with `R` work well.

```
python training/train_smooth.py --continue --recordings "D:\My recordings"
```

Either script writes its result straight into the weight file. Run `build.bat` afterwards and
you can play with your new model. To go back to the old one, use
`git checkout src/neural_weights.h` or `git checkout src/framegen_weights.h`.

These scripts are only a starting point. Change them, or train with something else entirely.
All that matters is that the weight file still fits the shader, and the test checks that for you.

## Testing your model

```
python training/score.py
```

This runs your model and the current one through CapView's real shaders, on the same pictures,
and prints a table. It also saves pictures of the spots where the two differ the most, so you
can see for yourself what changed.

Add `--recordings "D:\My recordings"` to try real games as well. It's worth doing: a model can
do well on made-up scenes and still look worse in a game.

## Sending it in

Open a pull request that changes only the weight file. If you improved the training scripts
too, please send those separately.

In the description, tell me:

- what you changed and why
- what you trained it on
- that you're allowed to use that material, and that you're happy to share the model under
  CapView's [MIT license](LICENSE)

Please don't add game recordings or screenshots of games to the repository. That footage
belongs to the people who made the games.

## What happens next

1. GitHub runs the same test. If it's your first pull request here, I have to start it for you.
   Open the "Model test" check to see the table. If the new model is clearly worse at
   something, the check fails and the table shows where.
2. I run it on my own recordings, on pictures that nobody has trained on, and check that it
   isn't slower.
3. I play with it for a while. Numbers miss things that you notice right away in a game, so
   this part decides.

If it doesn't make it in, I'll tell you why. A model that's better at one thing and worse at
another is still useful to hear about.
