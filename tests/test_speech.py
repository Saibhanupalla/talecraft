"""Speech-line helpers — no model access required."""

from talecraft.engine.speech import lines_from_gm, normalize_speaker
from talecraft.engine.state import GMResponse, SpokenLine
from talecraft.world.schema import Character, WorldBible


def _bible() -> WorldBible:
    return WorldBible(
        book="b",
        title="t",
        chapters=[],
        characters=[
            Character(
                canonical_name="Jim Hawkins",
                aliases=["Jim"],
                role="protagonist",
                chapters=[1],
            ),
            Character(
                canonical_name="Billy Bones",
                aliases=["the captain"],
                role="guest",
                chapters=[1],
            ),
        ],
        locations=[],
        timeline=[],
        meta={"protagonist": "Jim Hawkins", "protagonist_aliases": ["Jim"]},
    )


def test_normalize_speaker_maps_jim_to_narrator():
    bible = _bible()
    assert normalize_speaker("Jim", bible) == "narrator"
    assert normalize_speaker("the captain", bible) == "Billy Bones"
    assert normalize_speaker("narrator") == "narrator"


def test_lines_from_gm_prefers_script_over_narration():
    gm = GMResponse(
        narration="ignored recap",
        location="the inn",
        lines=[
            SpokenLine(speaker="narrator", text="You watch the door."),
            SpokenLine(speaker="Billy Bones", text="Take this spyglass, boy."),
        ],
    )
    lines = lines_from_gm(gm, _bible())
    assert [line.speaker for line in lines] == ["narrator", "Billy Bones"]
    assert lines[1].text.startswith("Take this")


def test_lines_from_gm_falls_back_to_narration():
    gm = GMResponse.model_construct(
        lines=[], narration="You stand in the parlour.", location="the parlour"
    )
    lines = lines_from_gm(gm, _bible())
    assert lines == [SpokenLine(speaker="narrator", text="You stand in the parlour.")]
