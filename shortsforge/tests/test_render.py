import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.render import _ass_timestamp, _escape_path_for_ffmpeg_filter, build_ass_subtitles, build_video_filter

STYLE_CFG = {"font": "Arial Black", "font_size": 72, "outline_width": 4}


def test_ass_timestamp_format():
    assert _ass_timestamp(0.0) == "0:00:00.00"
    assert _ass_timestamp(61.5) == "0:01:01.50"
    assert _ass_timestamp(3661.23) == "1:01:01.23"


def test_escape_path_handles_drive_colon_and_uses_forward_slashes():
    path = Path("C:/Users/Administrator/Desktop/Proyectos/Ck7 2Shorts/shortsforge/clip.ass")
    escaped = _escape_path_for_ffmpeg_filter(path)
    # only the drive-letter colon's escape backslash should be present -- no path-separator
    # backslashes left over (those were converted to forward slashes first)
    assert escaped.startswith("C\\:/Users/")
    assert escaped.count("\\") == 1


def test_build_ass_subtitles_one_word_at_a_time_rebased_to_clip_start():
    words = [
        {"start": 19.1, "end": 19.4, "word": "Wait,"},
        {"start": 19.4, "end": 19.6, "word": "wait,"},
        {"start": 100.0, "end": 100.5, "word": "outside_clip_range"},
    ]
    ass = build_ass_subtitles(words, clip_start=19.1, clip_end=33.6, style_cfg=STYLE_CFG)

    assert "outside_clip_range".upper() not in ass
    assert "Dialogue: 0,0:00:00.00,0:00:00.30,Default,,0,0,0,,WAIT," in ass
    assert "Dialogue: 0,0:00:00.30,0:00:00.50,Default,,0,0,0,,WAIT," in ass
    assert "Style: Default,Arial Black,72," in ass


def test_build_video_filter_facecam_requires_dimensions():
    cfg = {"facecam": {"x": 0, "y": 0, "width": 0, "height": 0}}
    try:
        build_video_filter("facecam_top_gameplay_bottom", cfg, Path("clip.ass"))
        assert False, "expected RuntimeError for unconfigured facecam dimensions"
    except RuntimeError:
        pass


def test_build_video_filter_centered_crop_produces_correct_aspect_math():
    cfg = {"facecam": {"x": 0, "y": 0, "width": 0, "height": 0}}
    filt = build_video_filter("centered_crop", cfg, Path("clip.ass"))
    assert "crop=ih*9/16:ih:(iw-ih*9/16)/2:0" in filt
    assert "scale=1080:1920" in filt
    assert "[vout]" in filt
