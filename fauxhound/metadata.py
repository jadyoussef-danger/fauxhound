"""Look for traces that AI tools leave in files. No model needed.

A hit is strong evidence. No hit means nothing: most sites strip metadata.
Content Credentials (C2PA) signatures are not verified, only searched for.
"""
import mmap
import os
import re

from PIL import Image

# IPTC "digital source type" values, used in both XMP and C2PA manifests.
SOURCE_TYPES = {
    b"trainedAlgorithmicMedia": "File is labelled as AI-generated (IPTC/C2PA source type)",
    b"compositeWithTrainedAlgorithmicMedia": "File is labelled as partly AI-generated or AI-edited (IPTC/C2PA source type)",
}
GENERATORS = re.compile(
    r"midjourney|dall[-·]?e\b|stable diffusion|novelai|comfyui|invokeai|adobe firefly|automatic1111", re.I
)
EXIF_TAGS = {0x010E: "ImageDescription", 0x0131: "Software", 0x013B: "Artist"}


def scan_bytes(path):
    """Search the whole file for AI source-type labels."""
    if os.path.getsize(path) == 0:
        return []
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        return [message for marker, message in SOURCE_TYPES.items() if data.find(marker) != -1]


def scan_image(path):
    found = scan_bytes(path)
    with Image.open(path) as img:
        img.load()  # PNG text stored after the pixels is only read on load
        info = {k: v for k, v in img.info.items() if isinstance(v, str)}
        exif = img.getexif()

    if "Steps:" in info.get("parameters", "") and "Sampler:" in info["parameters"]:
        found.append("Stable Diffusion generation settings are embedded in the image")
    if any('"class_type"' in info.get(key, "") for key in ("prompt", "workflow")):
        found.append("A ComfyUI workflow is embedded in the image")

    fields = {name: str(exif[tag]) for tag, name in EXIF_TAGS.items() if tag in exif}
    fields.update({key: info[key] for key in ("Software", "Source", "Description") if key in info})
    for name, value in fields.items():
        if match := GENERATORS.search(value):
            found.append(f"{name} metadata mentions {match.group(0)}")
    return found
