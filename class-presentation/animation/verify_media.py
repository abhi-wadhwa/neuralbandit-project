from bisect import bisect_right
from pathlib import Path
import sys

import av
import numpy as np
from PIL import Image
import pymupdf
import skia

from art import STORY, frame
from side_by_side import FILMS, paper_panel


def thumbnail(image, size=(400, 300)):
    return np.asarray(image.convert("RGB").resize(size, Image.Resampling.LANCZOS), dtype=np.int16)


def check_movie(movie, group, paper=None):
    scenes = [scene for scene in STORY if scene["group"] == group]
    starts = [scene["start"] for scene in scenes]
    expected_duration = sum(scene["length"] for scene in scenes)
    targets = sorted({
        round(24 * (scene["start"] + offset))
        for scene in scenes
        for beat in scene["beats"]
        for offset in [beat["at"] + 1 / 24, (beat["at"] + beat["settle"]) / 2, beat["settle"] + 0.16]
    })
    sample_number = 0
    decoded_count = 0
    largest = np.zeros(3)
    max_paper_error = 0.0
    panels = {}
    previous = -1
    with av.open(str(movie)) as container:
        chapters = container.chapters()
        assert len(chapters) == len(scenes) and len(container.streams.audio) == 0
        assert abs(container.duration / av.time_base - expected_duration) < 0.001
        for chapter, scene in zip(chapters, scenes):
            clock = float(chapter["time_base"])
            assert chapter["metadata"]["title"] == scene["title"]
            assert abs(chapter["start"] * clock - scene["start"]) < 0.001
            assert abs(chapter["end"] * clock - scene["start"] - scene["length"]) < 0.001
        video = container.streams.video[0]
        expected_width = 1920 if paper is not None else 1440
        assert (video.cctx.name, video.cctx.width, video.cctx.height) == ("h264", expected_width, 1080)
        assert abs(video.duration * float(video.time_base) - expected_duration) < 0.001
        for picture in container.decode(video):
            elapsed = float(picture.pts * picture.time_base)
            tick = round(24 * elapsed)
            assert tick > previous
            previous = tick
            decoded_count += 1
            if sample_number >= len(targets) or tick < targets[sample_number]:
                continue
            assert tick == targets[sample_number], (group, tick, targets[sample_number])
            scene = scenes[bisect_right(starts, elapsed) - 1]
            offset = elapsed - scene["start"]
            original = frame(scene, offset)
            rgba = original.toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
            image = picture.to_image()
            if paper is not None:
                index = bisect_right([b["at"] for b in scene["beats"]], offset) - 1
                key = scene["key"], index
                if key not in panels:
                    panels[key] = thumbnail(paper_panel(paper, scene, index), (248, 360))
                left = thumbnail(image.crop((0, 0, 744, 1080)), (248, 360))
                paper_error = np.abs(left - panels[key]).mean()
                max_paper_error = max(max_paper_error, paper_error)
                assert paper_error < 2.4, (key, elapsed, paper_error)
                image = image.crop((744, 98, 1920, 980))
            actual = thumbnail(image)
            expected = thumbnail(Image.fromarray(rgba))
            assert np.std(actual) > 18
            errors = np.abs(actual - expected)
            bands = np.array([errors[:85].mean(), errors[85:255].mean(), errors[255:].mean()])
            largest = np.maximum(largest, bands)
            if max(bands) >= 3.5:
                raise ValueError((scene["key"], elapsed, bands.tolist()))
            sample_number += 1
        assert decoded_count == video.frames
        assert previous == expected_duration * 24 - 1 and sample_number == len(targets)
    print(f"{movie.name}: {expected_duration} s, {len(chapters)} chapters, {decoded_count} decoded frames, "
          f"{sample_number} timed visual comparisons, max header/figure/caption RGB errors {largest.round(2)}, "
          f"max paper error {max_paper_error:.2f}", flush=True)


if __name__ == "__main__":
    location = Path(sys.argv[1])
    for group, names in FILMS.items():
        check_movie(location / names[0], group)
    if len(sys.argv) > 2:
        with pymupdf.open(sys.argv[2]) as doc:
            for group, names in FILMS.items():
                check_movie(location / names[1], group, doc)
