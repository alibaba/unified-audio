# QuarkAudio-Edit

Project repository for **QuarkAudio-Edit: Text-Guided Audio Editing via Atomic Planning and Progressive Reinforcement Learning**. The demo presents multi-step and atomic audio edits alongside source clips, reference audio, and baseline systems.

**The code will be released soon.**

## Repository contents

- Selected paper results and audio examples. [Results](results/)
- Model implementation release status. [Code](code/)
- Dataset access and documentation status. [Dataset](dataset/)
- Evaluation scripts and reproduction status. [Evaluation](eval/)

## Preview

From this directory, run:

```sh
python3 -m http.server 8080 --bind 127.0.0.1
```

Open [http://127.0.0.1:8080/](http://127.0.0.1:8080/). The listening room uses Web Audio to decode waveforms from the original files. Playback uses those same files, with one shared time cursor for the selected source and comparison track. The page requires no backend or build step.

## Update examples and paper materials

- **Listening room.** Edit `COMPLEX_DEMOS` and `BASELINE_DEMOS` in `assets/js/data.js`. Use relative audio URLs and keep the source, instruction, and variants for each example together. The atomic-operation key and the multi-step title determine the example's share link.
- **Additional audio.** Text-to-audio clips and their prompts are listed in `index.html`. The separate speech examples are attributed to VoiceCraft-X. The RealEdit benchmark table is under Results.
- **Paper materials.** Update title and metadata in `index.html`. The figures, benchmark tables, and anonymous citation are current-page content. Verify their final versions against the manuscript before release.

## Release

The page can be served from a static site root or subdirectory. Publish `index.html`, `.nojekyll`, and `assets/` together. Keep asset paths relative and use the final public URL for the Open Graph image.

The current page identifies the submission as anonymous. Add approved author information, affiliations, paper/code links, and the final citation together when preparing the public version. Review redistribution permissions for the audio and figures included in that version.

The listening-room interaction draws on [LongCap](https://jctian98.github.io/longcap/). Audio and figures follow their respective source terms.
