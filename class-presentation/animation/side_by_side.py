from argparse import ArgumentParser
from pathlib import Path
import json
import subprocess

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
import pymupdf


PANEL_WIDTH, SCREEN_HEIGHT = 744, 1080
PAPER_BG = "#EDF0EB"
INK, MUTED, GREEN = "#192F32", "#47605D", "#006B60"
FONTS = Path("/System/Library/Fonts/Supplemental")
STORY = json.loads((Path(__file__).parent / "story.json").read_text())["chapters"]

# The cutouts use PDF points from the submitted manuscript. Whole tables preserve
# their column headers. Optional y bands identify the row or equation being discussed.
FIGURES = {
    "forest": [(50, 494.5, 301, 600.3)] * 3,
    "committee": [(50, 348, 301, 513), (50, 433, 301, 513), (50, 520, 301, 590)],
    "weights": [(50, 433, 301, 513), (50, 433, 301, 513), (50, 520, 301, 673.5)],
    "design": [(50, 417.5, 301, 495)] * 2 + [(313, 162, 564, 271.8)],
    "reference": [(156, 125, 456, 205)] * 3,
    "primary": [(119, 125, 494, 216)] * 2 + [(126, 268, 487, 362)] * 2,
    "exception": [(119, 125, 494, 216)] * 3,
    "size": [(160, 414, 453, 484)] * 3,
    "scale": [(140, 505, 477, 591), (50, 81, 301, 218), (140, 505, 477, 591)],
    "sign": [(313, 516, 565, 633.2)] * 3,
}
BANDS = {
    ("weights", 1): (463, 486), ("weights", 2): (562, 589),
    ("reference", 1): (145.8, 156.7), ("reference", 2): (178.7, 189.6),
    ("primary", 0): (157, 168.3), ("primary", 1): (157, 168.3),
    ("primary", 2): (301.3, 312.3), ("primary", 3): (301.3, 312.3),
    ("exception", 1): (201.1, 212.5), ("exception", 2): (201.1, 212.5),
    ("size", 0): (435.7, 446.5), ("size", 1): (446.6, 457.5),
    ("scale", 1): (190.7, 213.3), ("sign", 2): (589.7, 622.0),
}
FILMS = {
    "talk": ("NeuralBandit — animated walkthrough.mp4", "Paper and animations.mp4"),
    "questions": ("Professor questions.mp4", "Professor questions with the paper.mp4"),
}


def typeface(filename, size):
    return ImageFont.truetype(str(FONTS / filename), size)


def draw_wrapped(draw, value, x, y, width, font, fill, line_height):
    line = ""
    for word in value.split():
        candidate = (line + " " + word).strip()
        if line and draw.textlength(candidate, font=font) > width:
            draw.text((x, y), line, font=font, fill=fill)
            line = word
            y += line_height
        else:
            line = candidate
    draw.text((x, y), line, font=font, fill=fill)


def read_cutout(page, rect, width):
    scale = 1.5 * width / rect.width
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=rect, alpha=False)
    height = round(width * rect.height / rect.width)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples).resize(
        (width, height), Image.Resampling.LANCZOS)


def paper_panel(doc, scene, index):
    beat = scene["beats"][index]
    page = doc[beat["page"] - 1]
    area = pymupdf.Rect(FIGURES[scene["key"]][index])
    band = BANDS.get((scene["key"], index))
    canvas = Image.new("RGB", (PANEL_WIDTH, SCREEN_HEIGHT), PAPER_BG)
    draw = ImageDraw.Draw(canvas)
    draw.line((PANEL_WIDTH - 1, 0, PANEL_WIDTH - 1, SCREEN_HEIGHT), fill="#B5C3B9", width=2)
    draw.text((42, 88), "FROM THE PAPER", font=typeface("Arial Bold.ttf", 20), fill=GREEN)
    draw.text((42, 131), f"Page {beat['page']} of {len(doc)}", font=typeface("Arial.ttf", 25), fill=MUTED)
    ref, _, detail = beat["passage"].partition(" · ")
    if ref.startswith("§"):
        ref = "Section " + ref[1:]
    draw.text((41, 202), ref, font=typeface("Georgia.ttf", 45), fill=INK)
    detail = detail[:1].upper() + detail[1:]
    draw_wrapped(draw, detail, 43, 268, 402, typeface("Arial.ttf", 26), MUTED, 33)

    thumb_w = 198
    thumb = read_cutout(page, page.rect, thumb_w)
    scale = thumb_w / page.rect.width
    locator = tuple(round(v * scale) for v in area)
    thumb_overlay = Image.new("RGBA", thumb.size)
    ImageDraw.Draw(thumb_overlay).rectangle(locator, fill=(0, 117, 99, 55), outline=(0, 96, 82, 255), width=2)
    thumb = Image.alpha_composite(thumb.convert("RGBA"), thumb_overlay).convert("RGB")
    tx, ty = 502, 59
    canvas.paste(thumb, (tx, ty))
    draw.rectangle((tx - 1, ty - 1, tx + thumb.width, ty + thumb.height), outline="#AABDAF", width=1)
    draw.line((42, 362, 700, 362), fill="#ACBFB3", width=2)

    cutout = read_cutout(page, area, 674)
    left, top = 35, 628 - cutout.height // 2
    draw.rectangle((18, top - 22, 725, top + cutout.height + 22), fill="white", outline="#CFD9D0", width=1)
    if band:
        overlay = Image.new("RGBA", cutout.size)
        row_top, row_bottom = [round((v - area.y0) * cutout.height / area.height) for v in band]
        row = ImageDraw.Draw(overlay)
        row.rectangle((0, row_top, cutout.width - 1, row_bottom), fill=(0, 110, 92, 25))
        cutout = Image.alpha_composite(cutout.convert("RGBA"), overlay).convert("RGB")
        draw.rectangle((left - 8, top + row_top, left - 5, top + row_bottom), fill=GREEN)
    canvas.paste(cutout, (left, top))
    draw.line((42, 930, 700, 930), fill="#ACBFB3", width=2)
    draw.text((42, 953), "Revisiting Reward Learning in Neural Bandit Committees",
              font=typeface("Georgia.ttf", 23), fill=INK)
    draw.text((42, 1000), "Abhi Wadhwa", font=typeface("Arial.ttf", 21), fill=MUTED)
    return canvas


def make(group, paper_file, media_dir, cache, panels_only):
    output = media_dir / FILMS[group][1]
    cache.mkdir(parents=True, exist_ok=True)
    scenes = [s for s in STORY if s["group"] == group]
    duration = sum(s["length"] for s in scenes)
    entries = []
    with pymupdf.open(paper_file) as doc:
        for scene in scenes:
            for i, beat in enumerate(scene["beats"]):
                path = cache / f"{scene['key']}-{i}.png"
                paper_panel(doc, scene, i).save(path)
                entries.append((scene["start"] + beat["at"], path.name))
    if panels_only:
        return
    lines = ["ffconcat version 1.0"]
    for i, (start, name) in enumerate(entries):
        end = entries[i + 1][0] if i + 1 < len(entries) else duration
        lines.extend([f"file '{name}'", f"duration {end - start}"])
    lines.append(f"file '{entries[-1][1]}'")
    playlist = cache / (group + ".ffconcat")
    playlist.write_text("\n".join(lines) + "\n")
    filters = ("[0:v:0]scale=1176:882:flags=lanczos,setsar=1,"
               "pad=1920:1080:744:98:color=0xF8F6EF[stage];"
               "[stage][1:v:0]overlay=0:0:eof_action=repeat:format=yuv420[film]")
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(media_dir / FILMS[group][0]), "-f", "concat", "-safe", "0", "-i", str(playlist),
        "-filter_complex", filters, "-map", "[film]", "-map_metadata", "0", "-map_chapters", "0",
        "-t", str(duration), "-fps_mode", "vfr", "-enc_time_base", "1:24", "-threads", "4",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-tune", "animation",
        "-bf", "0", "-g", "96", "-force_key_frames", ",".join(str(at) for at, _ in entries),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ], check=True)
    print(output, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("group", choices=FILMS)
    parser.add_argument("paper", type=Path)
    parser.add_argument("media", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--panels-only", action="store_true")
    args = parser.parse_args()
    make(args.group, args.paper, args.media, args.cache, args.panels_only)
