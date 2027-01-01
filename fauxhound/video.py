"""Video scoring: sample frames across the clip and score each as an image.

This looks at frames only. It does not analyse motion or sound.
"""
import statistics

import av

from .image import score_images


def sample_frames(path, count):
    """Return up to `count` (seconds, PIL image) pairs spread evenly over the video."""
    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError("no video track found")
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        if stream.duration:
            duration, start = float(stream.duration * stream.time_base), float((stream.start_time or 0) * stream.time_base)
        elif container.duration:
            duration, start = container.duration / av.time_base, (container.start_time or 0) / av.time_base
        else:
            raise ValueError("cannot tell how long this video is")

        frames = []
        last = None
        for i in range(count):
            target = start + duration * (i + 0.5) / count
            container.seek(int(target / stream.time_base), stream=stream)
            frame = None
            for frame in container.decode(stream):
                if frame.time is None or frame.time >= target:
                    break
            if frame is None or frame.pts == last:
                continue  # very short clip: the same frame came up twice
            last = frame.pts
            image = frame.to_image()
            if rotation := getattr(frame, "rotation", 0):
                image = image.rotate(rotation, expand=True)
            frames.append(((frame.time or target) - start, image))
    if not frames:
        raise ValueError("could not read any frames")
    return frames


def score_video(path, frame_count=8):
    """Return (median frame probability, [(seconds, probability), ...])."""
    frames = sample_frames(path, frame_count)
    scores = score_images([image for _, image in frames], crop_count=1)
    return statistics.median(scores), [(t, s) for (t, _), s in zip(frames, scores)]
