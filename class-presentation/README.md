# Five-minute class presentation

The talk follows *Revisiting Reward Learning in Neural Bandit Committees* from the selected-reward example to the six-task comparison and the smaller committee. The timed version is silent for live narration and runs 4:36. Two additional animations are available for the professor’s five-minute Q&A.

| What you want to do | Open |
| --- | --- |
| Present at your own pace on a Mac | [Mac presenter ZIP](files/Neural%20Bandit%20Presenter.zip) |
| Play the paper and animations together on one screen | [4:36 walkthrough](files/Paper%20and%20animations.mp4) |
| Pull up the learning-rate or committee-size question | [0:46 Q&A video with the paper](files/Professor%20questions%20with%20the%20paper.mp4) |
| Rehearse the narration and eight professor questions | [Three-page speaker guide](files/Paper%20walkthrough%20%E2%80%94%20speaker%20guide.pdf) |
| Present from a conventional slide deck | [Five slides](files/five-minute-presentation.pdf) and [timed cues](files/class-presentation-cues.pdf) |
| Show the animations next to your own PDF viewer | [Talk animations](files/NeuralBandit%20%E2%80%94%20animated%20walkthrough.mp4) and [Q&A animations](files/Professor%20questions.mp4) |

On macOS 13 or later, unzip the presenter, open **Neural Bandit Presenter**, and share its window. Press **→** for the next reveal and **←** to go back. **H** hides the controls. **Play through** follows the rehearsal timing. The chapter menu opens the two Q&A animations. The ZIP contains the application, original paper, both animation tracks, and chapter timings. The MP4s and PDFs open directly on other computers.

## Move to another computer

Clone the private repository while signed into GitHub as an account with access. Run this from the directory where you keep your projects.

```sh
gh repo clone abhi-wadhwa/neuralbandit-project
cd neuralbandit-project/class-presentation
```

The ready-to-present files are in [files](files/). To verify those eight files on a Mac, run `shasum -a 256 -c SHA256SUMS.txt` from this directory. The repository also holds the [submitted paper](../submission/paper.pdf), [supplement](../submission/supplement.pdf), [original course deck](../submission/presentation.pdf), and [research code and evidence instructions](../README.md).

## Edit or rebuild

Edit [storyboard.py](animation/storyboard.py) for the narration, timing, and paper coordinates. [art.py](animation/art.py) draws the figures, [side_by_side.py](animation/side_by_side.py) places the original PDF alongside them, and [main.swift](animation/main.swift) implements the Mac presenter. The [LaTeX deck and slide narration](slides/) are editable separately.

The original rendering environment used Python 3.12 on macOS with the system Georgia, Arial, and Avenir Next fonts. Prepare the rendering tools from this directory.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

| Command | Result |
| --- | --- |
| `make evidence` | Regenerate the chapter manifest and plotted data from the repository’s experiments and [recorded demonstration](animation/demo/report/results.md). |
| `make movies` | Rebuild the four MP4s in `build/`. |
| `make guide` | Rebuild the animated talk’s speaker guide in `build/`. |
| `make slides` | Rebuild the five-slide PDF and its cues in `build/`. Uses pdfLaTeX and latexmk. |
| `make presenter` | Build the Intel and Apple silicon app and its ZIP using the shipped animations. Uses Xcode Command Line Tools. |
| `make presenter MEDIA=build` | Package the animations you regenerated in `build/`. |
| `make verify` | Decode all four shipped videos and check chapter timing, rendered figures, and paper excerpts. Use `make verify MEDIA=build` for regenerated videos. |

The visual example uses round 30 of the seed-zero demonstration. The primary regret curves come from [the archived 20-seed comparison](../artifacts/extension_v4_analysis/curve_data.csv). The [private research releases](https://github.com/abhi-wadhwa/neuralbandit-project/releases) contain the original raw experiment archives.
