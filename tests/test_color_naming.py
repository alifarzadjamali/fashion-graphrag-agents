import pytest

from src.knowledge_graph.builder import build_graph
from src.utils.color_naming import REFERENCE_COLOURS, rgb_to_lab, simple_color_name


@pytest.mark.parametrize(
    ("hex_color", "name"),
    [
        ("#515356", "grey"),  # charcoal; RGB distance called this green
        ("#1f2a44", "navy"),
        ("#ca291d", "red"),
        ("#fcfafa", "white"),
        ("#722f37", "burgundy"),
        ("#a4c4e2", "light_blue"),
    ],
)
def test_names_common_garment_shades(hex_color, name):
    assert simple_color_name(hex_color) == name


def test_every_reference_name_is_a_graph_colour():
    colours = {e.name for e in build_graph().entities_of_type("Colour")}
    assert set(REFERENCE_COLOURS) == colours


def test_lab_of_white_and_black():
    assert rgb_to_lab((255, 255, 255))[0] == pytest.approx(100, abs=0.1)
    assert rgb_to_lab((0, 0, 0)) == pytest.approx((0, 0, 0), abs=0.1)


def test_rejects_bad_hex():
    with pytest.raises(ValueError):
        simple_color_name("#12345")
