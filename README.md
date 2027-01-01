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
| Likely AI-generated | The model scored it 80% or higher |
| Uncertain | The model scored it between 20% and 80% |
| No strong signs of AI | The model scored it 20% or lower. This does not prove it is real |

## How it works

- **Images** are scored by [Smaug-AI-Image-Detector](https://huggingface.co/abacusai/Smaug-AI-Image-Detector).
  Fauxhound also looks for Content Credentials and IPTC AI labels, Stable Diffusion settings and ComfyUI workflows.
- **Videos** are sampled at evenly spaced frames, and each frame is scored as an image. The result is the middle score.
- **Text** is scored in chunks by [Vanguard](https://huggingface.co/ShantanuT01/vanguard-ai-text-detector).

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
