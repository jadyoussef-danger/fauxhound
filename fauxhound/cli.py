import argparse
import json
import os
import sys
from pathlib import Path

from . import metadata

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".avif"}
VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
TEXT_TYPES = {".txt", ".md"}
MIN_WORDS = 75
# Text needs a higher bar: the model gives formal human writing, such as
# scientific abstracts, scores of 60-95%.
LIKELY_AI = {"text": 0.97, "image": 0.8, "video": 0.8}


def verdict(score, kind):
    if score >= LIKELY_AI[kind]:
        return "Likely AI-generated"
    if score <= 0.2:
        return "No strong signs of AI"
    return "Uncertain"


def kind_of(path):
    suffix = path.suffix.lower()
    for kind, types in (("image", IMAGE_TYPES), ("video", VIDEO_TYPES), ("text", TEXT_TYPES)):
        if suffix in types:
            return kind
    raise ValueError(f"unsupported file type '{suffix}'")


def check_text(text):
    from .text import score_text

    score = score_text(text)
    notes = []
    words = len(text.split())
    if words < MIN_WORDS:
        notes.append(f"Only {words} words. Results on short text are unreliable; use {MIN_WORDS}+ words.")
    return {"kind": "text", "score": score, "evidence": [], "notes": notes}


def check_image(path):
    from PIL import Image

    from .image import score_images

    evidence = metadata.scan_image(path)
    with Image.open(path) as img:
        score = score_images([img])[0]
    return {"kind": "image", "score": score, "evidence": evidence, "notes": []}


def check_video(path, frames):
    from .video import score_video

    evidence = metadata.scan_bytes(path)
    score, per_frame = score_video(str(path), frames)
    return {
        "kind": "video",
        "score": score,
        "evidence": evidence,
        "notes": ["Only still frames were checked, not motion or sound."],
        "frames": [{"seconds": round(t, 2), "score": round(s, 4)} for t, s in per_frame],
    }


def check_file(path, frames):
    if not path.is_file():
        raise ValueError("file not found")
    kind = kind_of(path)
    if kind == "text":
        return check_text(path.read_text(encoding="utf-8-sig"))
    return check_image(path) if kind == "image" else check_video(path, frames)


def finish(name, result):
    """Add the name and verdict. Metadata evidence outranks the model."""
    label = "AI label found in file" if result["evidence"] else verdict(result["score"], result["kind"])
    return {"input": name, "verdict": label, **result, "score": round(result["score"], 4)}


def show(result):
    print(f"\n{result['input']}  ({result['kind']})")
    print(f"  {result['verdict']}")
    print(f"  Model score: {result['score']:.0%} AI")
    for line in result["evidence"]:
        print(f"  Evidence: {line}")
    if "frames" in result:
        print("  Frames: " + "  ".join(f"{f['seconds']:.1f}s={f['score']:.0%}" for f in result["frames"]))
    for line in result["notes"]:
        print(f"  Note: {line}")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="fauxhound",
        description="Estimate whether text, images or videos were AI-generated. Everything runs on this computer.",
        epilog="Scores are estimates and are sometimes wrong. Never use them as proof against a person.",
    )
    parser.add_argument("files", nargs="*", help="image, video or text files; use - to read text from standard input")
    parser.add_argument("-t", "--text", help="check this text directly")
    parser.add_argument("--frames", type=positive_int, default=8, help="video frames to check (default: 8)")
    parser.add_argument("--json", action="store_true", help="print results as JSON")
    args = parser.parse_args(argv)
    if not args.files and args.text is None:
        parser.error("give at least one file, or use --text")

    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")  # odd file names must not crash a Windows console
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

    jobs = [("text", lambda: check_text(args.text))] if args.text is not None else []
    for name in args.files:
        if name == "-":
            jobs.append(("stdin", lambda: check_text(sys.stdin.buffer.read().decode("utf-8-sig"))))
        else:
            jobs.append((name, lambda path=Path(name): check_file(path, args.frames)))

    results, failed = [], False
    for name, job in jobs:
        try:
            result = finish(name, job())
        except (ValueError, OSError) as error:  # PIL and PyAV errors are subclasses of these
            failed = True
            result = {"input": name, "error": str(error)}
            if not args.json:
                print(f"\n{name}\n  Error: {error}", file=sys.stderr)
        else:
            if not args.json:
                show(result)
        results.append(result)
    if args.json:
        print(json.dumps(results, indent=2))
    return 1 if failed else 0
