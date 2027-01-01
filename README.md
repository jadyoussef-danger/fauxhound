# Fauxhound

Sniffs out AI-generated text, images and videos from the command line.

It runs on your own computer with free, open models. Your files are never uploaded.

> **Scores are estimates and are sometimes wrong.** Real work gets flagged and AI work gets missed.
> Never use a score as proof against a person.

## Install

You need Python 3.10 or newer. Download or clone this repository, open a terminal in its folder, and run:

```
pip install .
```

The models download the first time you use them: about 0.9 GB for images and video, and 1.6 GB for text.
After that, Fauxhound works offline.

## Use

```
fauxhound photo.jpg
fauxhound clip.mp4 essay.txt photo.png
fauxhound --text "Paste the text to check here"
```

| Option | What it does |
|---|---|
| `--text "..."` | Check text directly |
| `-` | Read text from standard input |
| `--frames N` | Check N video frames (default 8). More is slower |
| `--json` | Print JSON for use in scripts |

Supported files: JPG, PNG, WebP, BMP, GIF, TIFF, AVIF, MP4, MOV, MKV, WebM, AVI, M4V, TXT and MD.

## Read the results

| Verdict | Meaning |
|---|---|
| AI label found in file | The file carries a label or settings left by an AI tool. Strong evidence, but labels can be faked |
| Likely AI-generated | The model scored it 80% or higher, or 97% or higher for text |
| Uncertain | The score is in between, so treat it as no answer |
| No strong signs of AI | The model scored it 20% or lower. This does not prove it is real |

## How it works

- **Images** are scored by [Smaug-AI-Image-Detector](https://huggingface.co/abacusai/Smaug-AI-Image-Detector).
  Fauxhound also looks for Content Credentials and IPTC AI labels, Stable Diffusion settings and ComfyUI workflows.
- **Videos** are sampled at evenly spaced frames, and each frame is scored as an image. The result is the middle score.
- **Text** is scored in chunks by [Vanguard](https://huggingface.co/ShantanuT01/vanguard-ai-text-detector).

## Accuracy

These are small spot checks run on 1 January 2027, not a benchmark. Expect different results on your own files.

| Samples | Correct | Uncertain | Wrong |
|---|---|---|---|
| 16 AI images | 10 | 1 | 5 missed |
| 12 real photos | 12 | 0 | 0 |
| 6 AI videos | 4 | 1 | 1 missed |
| 6 real videos | 4 | 1 | 1 false alarm |
| 16 AI texts | 16 | 0 | 0 |
| 22 human texts | 5 | 17 | 0 |

- Four of the AI videos were caught by the AI label in the file. Many websites strip these labels, and without them
  one of the four would have been uncertain.
- The model often gives formal human writing a high score. Of 18 human-written scientific abstracts, 17 came out
  uncertain. At an 80% cutoff, 6 would have been wrongly flagged, which is why text needs 97%. That cutoff was chosen
  using 20 of the texts above and then checked on the other 18.
- The AI texts came straight from chatbots. Edited or paraphrased AI text is harder to catch and was not tested.
- Images and text are from the [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) and
  [RAID](https://huggingface.co/datasets/liamdugan/raid) datasets, plus two texts written by Claude. AI videos are from
  Sora 2, Veo 3 and Kling.

**Speed:** on an older 4-thread laptop processor with no graphics card, a video took about a minute and a text about
10 seconds, plus up to a minute to start. An NVIDIA or Apple graphics chip is used automatically if PyTorch supports it.

## Limits

- Text detection is for English, and is unreliable below about 75 words.
- Video detection ignores motion and sound, so it cannot spot a cloned voice.
- Small AI edits inside a real photo can be missed.
- New AI generators can be missed until the models are updated.
- Content Credentials are searched for, but their signatures are not verified.

## Development

```
pip install -e ".[dev]"
pytest
```

The tests use fake models, so they download nothing.

## License

Fauxhound's code is [MIT](LICENSE). The models are downloaded separately under their own licenses:
Smaug-AI-Image-Detector is Apache-2.0 and Vanguard is MIT.
