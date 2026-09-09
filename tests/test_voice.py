"""Voice-layer unit tests that require no model downloads."""

from talecraft.voice.ambience import cue_for_chapter, cue_for_text
from talecraft.voice.tts import VoicePreset, cast_voices, split_sentences
from talecraft.world.schema import ChapterMeta, VoiceSheet, WorldBible


def _bible(**overrides) -> WorldBible:
    defaults = dict(
        book="b", title="t", chapters=[], characters=[], locations=[], timeline=[]
    )
    return WorldBible(**{**defaults, **overrides})


# ---------------------------------------------------------------------------
# Ambience cues
# ---------------------------------------------------------------------------


def test_cue_keyword_scoring():
    assert cue_for_text("storm at sea, thunder over the rigging") == "storm"
    assert cue_for_text("a quiet inn parlour, fireside and rum") == "tavern"
    assert cue_for_text("creaking timbers on the deck of the ship") == "ship"
    assert cue_for_text("") == "quiet"


def test_cue_for_chapter_uses_compiled_ambience():
    bible = _bible(
        chapters=[
            ChapterMeta(number=1, title="a", part="I", summary="s", ambience="waves on the shore"),
            ChapterMeta(number=2, title="b", part="I", summary="s", ambience=""),
        ]
    )
    assert cue_for_chapter(bible, 1).cue == "coast"
    assert cue_for_chapter(bible, 2).cue == "quiet"
    assert cue_for_chapter(bible, 99).cue == "quiet"


# ---------------------------------------------------------------------------
# TTS casting + sentence chunking
# ---------------------------------------------------------------------------


def _sheet(character: str, tts_profile: str) -> VoiceSheet:
    return VoiceSheet(
        character=character,
        persona="p",
        speech_style="s",
        sample_lines=["line"],
        tts_profile=tts_profile,
    )


def test_cast_voices_deterministic_and_distinct():
    bible = _bible(
        voice_sheets=[
            _sheet("Long John Silver", "gravelly, slow, West Country"),
            _sheet("Doctor Livesey", "crisp, precise, educated"),
            _sheet("Mrs. Hawkins", "warm woman's voice, motherly"),
        ]
    )
    presets = cast_voices(bible)
    assert presets == cast_voices(bible)  # deterministic
    assert presets["Long John Silver"].voice != presets["Doctor Livesey"].voice
    assert presets["Long John Silver"].speed == 0.9  # "slow"
    assert presets["Mrs. Hawkins"].voice.startswith(("bf_", "af_"))  # female pool


def test_split_sentences_bounds_chunk_size():
    text = "One. Two! Three? " + "clause, " * 80 + "end."
    parts = split_sentences(text, max_chars=120)
    assert parts[0] == "One."
    assert parts[1] == "Two!"
    assert parts[2] == "Three?"
    assert all(len(p) <= 120 for p in parts)
    assert "".join(parts).count("end") == 1


def test_voice_preset_defaults():
    assert VoicePreset(voice="bm_george").speed == 1.0


def test_speaker_cards_are_stable_and_distinct():
    from talecraft.voice.identity import hue_for, initials_for, speaker_card

    assert initials_for("narrator") == "N"
    assert initials_for("Long John Silver") == "JS"
    assert initials_for("Billy Bones") == "BB"
    assert hue_for("narrator") == 38
    silver = speaker_card("Long John Silver")
    bones = speaker_card("Billy Bones")
    assert silver == speaker_card("Long John Silver")
    assert silver["hue"] != bones["hue"]
    assert silver["initials"] == "JS"
