#!/usr/bin/env python3
"""Generate narrated training videos for each CameraAI+ menu and module.

Run: python3 docs/scripts/generate_training_videos.py --ffmpeg /path/to/ffmpeg
Requires Pillow in the selected Python environment. No network access or
running application services are used, so no camera, event, or credential data
can reach the output. Temporary audio and frames stay outside the repository.
Use --catalog-only to rebuild the player HTML from the existing catalog.
"""

import argparse
import html
import json
import math
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
LESSONS = Path(__file__).with_name("training-lessons.json")
DEST = ROOT / "static/training"
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
RATE = 22050
DISCLOSURE = (
    "Narrated concept walkthrough. No screen recording, camera footage, or "
    "personal data is shown."
)


def run(args):
    subprocess.run([str(arg) for arg in args], check=True, timeout=300)


def timestamp(seconds):
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3600000)
    minutes, milliseconds = divmod(milliseconds, 60000)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02}.{milliseconds:03}"


def text_block(draw, text, position, width, size, color="#e5edf9", bold=False):
    font = ImageFont.truetype(BOLD if bold else FONT, size)
    x, y = position
    line = ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and draw.textlength(candidate, font=font) > width:
            draw.text((x, y), line, font=font, fill=color)
            y += size + 12
            line = word
        else:
            line = candidate
    if line:
        draw.text((x, y), line, font=font, fill=color)
    return y + size + 12


def frame(lesson, scene, index):
    image = Image.new("RGB", (1920, 1080), "#0b1324")
    draw = ImageDraw.Draw(image)
    text_block(
        draw,
        f"CAMERAAI+ TRAINING  /  {lesson['menu'].upper()}",
        (48, 24),
        1824,
        24,
        "#69d4ee",
        True,
    )
    text_block(draw, scene["title"], (48, 64), 1824, 42, bold=True)
    text_block(draw, lesson["title"], (48, 128), 1824, 27, "#b3c3d9")
    draw.rounded_rectangle((48, 205, 1872, 960), radius=18, fill="#17263d")
    text_block(draw, DISCLOSURE, (90, 245), 1740, 28, "#69d4ee", True)
    y = 330
    for number, bullet in enumerate(scene["bullets"]):
        active = number == index
        y = text_block(
            draw,
            "• " + bullet,
            (100, y),
            1660,
            40,
            "#69d4ee" if active else "#e5edf9",
            active,
        )
        y += 18
    if y > 920:
        raise ValueError(f"Concept text overflows: {lesson['slug']}")
    text_block(
        draw, f"Where to find it: {lesson['nav']}", (48, 995), 1600, 25, "#69d4ee"
    )
    text_block(
        draw,
        f"Step {index + 1} of {len(lesson['scenes'])}",
        (1630, 995),
        270,
        25,
        "#b3c3d9",
    )
    return image


def validate(lessons):
    slugs = set()
    for lesson in lessons:
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", lesson["slug"]):
            raise ValueError(f"Invalid slug: {lesson.get('slug')}")
        if lesson["slug"] in slugs:
            raise ValueError(f"Duplicate slug: {lesson['slug']}")
        slugs.add(lesson["slug"])
        for key in ("menu", "title", "doc", "nav"):
            if not lesson.get(key, "").strip():
                raise ValueError(f"{lesson['slug']} is missing {key}")
        if not 3 <= len(lesson["scenes"]) <= 5:
            raise ValueError(f"{lesson['slug']} needs three to five scenes")
        for scene in lesson["scenes"]:
            if not scene["narration"].strip():
                raise ValueError(f"{lesson['slug']} has empty narration")
            if not 1 <= len(scene["bullets"]) <= 4:
                raise ValueError(f"{lesson['slug']} scenes need one to four bullets")
        for text in [lesson["title"], lesson["nav"], *lesson["doc"].split()]:
            if "\u2014" in text or "\u2013" in text:
                raise ValueError(f"{lesson['slug']} must not use a dash")


def render_lesson(lesson, work, ffmpeg, voice, destination):
    lesson = json.loads(json.dumps(lesson))
    slug = lesson["slug"]
    lesson.update(
        covers=[scene["title"] for scene in lesson["scenes"]],
        video=f"{slug}.mp4",
        poster=f"{slug}.jpg",
        captions=f"{slug}.vtt",
        cues=[],
    )
    pcm = bytearray()
    image_list = []
    for index, scene in enumerate(lesson["scenes"]):
        scene["start"] = len(pcm) / (RATE * 2)
        # Synthesize one sentence at a time so caption boundaries come from
        # measured audio instead of estimated word timing. Concatenating PCM
        # avoids the padding AAC introduces per segment.
        for sentence in re.split(r"(?<=[.!?])\s+", scene["narration"]):
            audio = work / "sentence.wav"
            run(
                [
                    "/usr/bin/say",
                    "-v",
                    voice,
                    "-r",
                    "155",
                    "-o",
                    audio,
                    "--file-format=WAVE",
                    "--data-format=LEI16@22050",
                    sentence,
                ]
            )
            with wave.open(str(audio), "rb") as source:
                if (
                    source.getnchannels(),
                    source.getsampwidth(),
                    source.getframerate(),
                ) != (1, 2, RATE):
                    raise ValueError("Unexpected speech audio format")
                start = len(pcm) / (RATE * 2)
                pcm.extend(source.readframes(source.getnframes()))
                end = len(pcm) / (RATE * 2)
            lesson["cues"].append(
                {"start": round(start, 3), "end": round(end, 3), "text": sentence}
            )
            pcm.extend(bytes(round(RATE * 0.12) * 2))
        # Align slide transitions to a half-second video frame boundary.
        end = math.ceil((len(pcm) / (RATE * 2) + 0.4) * 2) / 2
        pcm.extend(bytes(round(end * RATE) * 2 - len(pcm)))
        scene["duration"] = end - scene["start"]
        slide = frame(lesson, scene, index)
        image_path = work / f"scene-{index}.png"
        slide.save(image_path)
        if index == 0:
            slide.save(destination / lesson["poster"], quality=88)
        image_list.extend(
            [f"file '{image_path.name}'", f"duration {scene['duration']}"]
        )
    lesson["duration"] = len(pcm) / (RATE * 2)
    with wave.open(str(work / "narration.wav"), "wb") as audio:
        audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        audio.writeframes(pcm)
    image_list.append(f"file 'scene-{len(lesson['scenes']) - 1}.png'")
    (work / "frames.txt").write_text("\n".join(image_list) + "\n")
    run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "1",
            "-i",
            work / "frames.txt",
            "-i",
            work / "narration.wav",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-t",
            lesson["duration"],
            "-r",
            "2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-tune",
            "stillimage",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "2",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-movflags",
            "+faststart",
            work / "lesson.mp4",
        ]
    )
    shutil.copyfile(work / "lesson.mp4", destination / lesson["video"])
    lesson["bytes"] = (destination / lesson["video"]).stat().st_size
    captions = ["WEBVTT", ""]
    for cue in lesson["cues"]:
        captions.extend(
            [
                f"{timestamp(cue['start'])} --> {timestamp(cue['end'])}",
                html.escape(cue["text"], quote=False),
                "",
            ]
        )
    (destination / lesson["captions"]).write_text("\n".join(captions), encoding="utf-8")
    return lesson


def write_catalog(catalog):
    template = Path(__file__).with_name("training.template.html").read_text()
    template = template.replace("{{LESSON_COUNT}}", str(len(catalog)))
    template = template.replace(
        "{{MINUTES}}", str(math.ceil(sum(item["duration"] for item in catalog) / 60))
    )
    data = json.dumps(catalog, ensure_ascii=False, indent=2).replace("<", "\\u003c")
    template = template.replace("{{LESSONS_JSON}}", data)
    (DEST / "index.html").write_text(template, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--voice", default="Samantha")
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--catalog-only", action="store_true")
    args = parser.parse_args()
    lessons = json.loads(LESSONS.read_text())
    validate(lessons)
    if args.catalog_only:
        write_catalog(json.loads((DEST / "catalog.json").read_text()))
        return
    if not args.ffmpeg or not Path("/usr/bin/say").is_file():
        parser.error(
            "Media generation requires macOS say and --ffmpeg (or ffmpeg on PATH)"
        )
    if args.only:
        missing = set(args.only) - {lesson["slug"] for lesson in lessons}
        if missing:
            parser.error(f"Unknown lesson: {', '.join(sorted(missing))}")
        lessons = [lesson for lesson in lessons if lesson["slug"] in args.only]
    catalog = []
    with tempfile.TemporaryDirectory(prefix="frigate-training-") as temporary:
        for lesson in lessons:
            print(f"Rendering {lesson['slug']}", flush=True)
            destination = DEST / lesson["slug"]
            destination.mkdir(parents=True, exist_ok=True)
            catalog.append(
                render_lesson(
                    lesson, Path(temporary), args.ffmpeg, args.voice, destination
                )
            )
    (DEST / "catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_catalog(catalog)
    print(
        f"Created {len(catalog)} lessons; "
        f"{sum(item['duration'] for item in catalog):.1f} seconds.",
        flush=True,
    )


if __name__ == "__main__":
    main()
