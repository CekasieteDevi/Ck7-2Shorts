import sys
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.export import (
    build_edl,
    build_fcpxml,
    build_srt,
    frame_accurate_seconds,
    fraction_to_fcpxml_time,
    parse_fps,
    seconds_to_edl_timecode,
)

NTSC_29_97 = "30000/1001"
PAL_25 = "25/1"

VIDEO_PATH = Path("C:/videos/gameplay.mp4")
METADATA_2997 = {
    "duration_seconds": 3600.0, "width": 1920, "height": 1080,
    "fps": 29.97, "fps_raw": NTSC_29_97, "has_audio": True,
}
CLIP = {"start": 19.1, "end": 33.6}


def test_parse_fps_rational_vs_whole():
    assert parse_fps(NTSC_29_97) == Fraction(30000, 1001)
    assert parse_fps("30/1") == Fraction(30, 1)
    assert parse_fps(None, fallback=30.0) == Fraction(30, 1)


def test_frame_accurate_seconds_snaps_to_frame_grid():
    fps = Fraction(30, 1)
    # 1.0s is exactly frame 30 at 30fps; 1.008s should also snap to frame 30 (nearest)
    assert frame_accurate_seconds(1.0, fps) == Fraction(1, 1)
    assert frame_accurate_seconds(1.008, fps) == Fraction(1, 1)
    # 1.02s is closer to frame 31 (1.0333s) than frame 30 -- actually nearer to frame 31
    snapped = frame_accurate_seconds(1.02, fps)
    assert snapped * fps == round(1.02 * float(fps))


def test_fraction_to_fcpxml_time_format():
    assert fraction_to_fcpxml_time(Fraction(5, 1)) == "5s"
    assert fraction_to_fcpxml_time(Fraction(1001, 30000)) == "1001/30000s"


def test_fcpxml_is_well_formed_and_frame_accurate_at_2997fps():
    xml_str = build_fcpxml(VIDEO_PATH, METADATA_2997, CLIP, "Test Clip")

    # must parse as valid XML (strip our manual DOCTYPE line, ET can't handle DOCTYPE)
    body = xml_str.split("<!DOCTYPE fcpxml>", 1)[1].strip()
    root = ET.fromstring(body)

    assert root.tag == "fcpxml"
    assert root.attrib["version"] == "1.9"

    fmt = root.find("resources/format")
    fps = Fraction(30000, 1001)
    assert fmt.attrib["frameDuration"] == fraction_to_fcpxml_time(1 / fps)

    asset = root.find("resources/asset")
    media_rep = asset.find("media-rep")
    assert media_rep.attrib["src"] == VIDEO_PATH.resolve().as_uri()

    asset_clip = root.find("library/event/project/sequence/spine/asset-clip")
    expected_start = frame_accurate_seconds(CLIP["start"], fps)
    expected_duration = frame_accurate_seconds(CLIP["end"], fps) - expected_start
    assert asset_clip.attrib["start"] == fraction_to_fcpxml_time(expected_start)
    assert asset_clip.attrib["duration"] == fraction_to_fcpxml_time(expected_duration)
    # offset within the new sequence is always 0s: it's a single-clip timeline
    assert asset_clip.attrib["offset"] == "0s"


def test_fcpxml_omits_audio_attrs_when_source_has_no_audio():
    metadata = {**METADATA_2997, "has_audio": False}
    xml_str = build_fcpxml(VIDEO_PATH, metadata, CLIP, "Silent Clip")
    body = xml_str.split("<!DOCTYPE fcpxml>", 1)[1].strip()
    asset = ET.fromstring(body).find("resources/asset")
    assert asset.attrib["hasAudio"] == "0"
    assert "audioSources" not in asset.attrib


def test_edl_timecode_matches_clip_bounds_at_2997fps():
    fps = Fraction(30000, 1001)
    edl_str = build_edl(VIDEO_PATH, METADATA_2997, CLIP, "Test Clip", event_number=1)

    assert "TITLE: Test Clip" in edl_str
    assert "FCM: NON-DROP FRAME" in edl_str

    event_line = next(line for line in edl_str.splitlines() if line.startswith("001"))
    src_in, src_out, rec_in, rec_out = event_line.split()[-4:]
    assert src_in == seconds_to_edl_timecode(CLIP["start"], fps)
    assert src_out == seconds_to_edl_timecode(CLIP["end"], fps)
    assert rec_in == "00:00:00:00"
    assert rec_out == seconds_to_edl_timecode(CLIP["end"] - CLIP["start"], fps)


def test_seconds_to_edl_timecode_rolls_over_correctly():
    fps = Fraction(30, 1)
    assert seconds_to_edl_timecode(0.0, fps) == "00:00:00:00"
    assert seconds_to_edl_timecode(1.0, fps) == "00:00:01:00"
    assert seconds_to_edl_timecode(61.5, fps) == "00:01:01:15"


def test_build_srt_groups_words_and_rebases_to_clip_start():
    words = [
        {"start": 19.1, "end": 19.4, "word": "Wait,"},
        {"start": 19.4, "end": 19.6, "word": "wait,"},
        {"start": 19.6, "end": 20.0, "word": "I"},
        {"start": 20.0, "end": 20.3, "word": "hear"},
        {"start": 20.3, "end": 20.8, "word": "something"},
        {"start": 100.0, "end": 100.5, "word": "outside_clip_range"},
    ]
    srt = build_srt(words, clip_start=19.1, clip_end=33.6, max_words_per_line=2)

    blocks = srt.strip().split("\n\n")
    assert len(blocks) == 3  # 5 in-range words / 2 per line = 3 blocks (2,2,1)
    assert "outside_clip_range" not in srt

    first_block_lines = blocks[0].splitlines()
    assert first_block_lines[0] == "1"
    assert first_block_lines[1] == "00:00:00,000 --> 00:00:00,500"  # rebased: 19.1 - 19.1 = 0
    assert first_block_lines[2] == "Wait, wait,"
