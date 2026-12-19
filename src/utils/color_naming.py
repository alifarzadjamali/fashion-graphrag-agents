"""Map a measured RGB value to a colour name used by the knowledge graph.

Distances are measured in CIELAB, where equal distances look roughly equally
different to a person; plain RGB distance labels dark greys as green. A name may
have more than one reference shade (grey covers light grey and charcoal).
"""

from math import dist

REFERENCE_COLOURS: dict[str, tuple[tuple[int, int, int], ...]] = {
    "black": ((20, 20, 20),),
    "white": ((245, 245, 245), (236, 232, 222)),
    "grey": ((128, 128, 128), (70, 72, 76), (180, 182, 186)),
    "navy": ((31, 42, 68),),
    "blue": ((45, 91, 155), (70, 110, 170)),
    "light_blue": ((164, 196, 226),),
    "beige": ((215, 195, 155),),
    "camel": ((193, 154, 107),),
    "brown": ((120, 75, 45),),
    "olive": ((107, 112, 56),),
    "green": ((70, 125, 80), (40, 110, 60)),
    "burgundy": ((115, 30, 45),),
    "red": ((190, 40, 40),),
    "pink": ((230, 160, 175),),
    "yellow": ((230, 200, 60),),
    "orange": ((220, 120, 40),),
    "purple": ((110, 60, 130),),
}


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    value = hex_color.removeprefix("#")
    if len(value) != 6:
        raise ValueError(f"Expected a six-digit hexadecimal colour, got {hex_color!r}")
    try:
        red, green, blue = (int(value[index : index + 2], 16) for index in range(0, 6, 2))
    except ValueError as error:
        raise ValueError(f"Invalid hexadecimal colour: {hex_color!r}") from error
    return red, green, blue


def rgb_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """sRGB (D65) to CIELAB."""

    def linear(channel: int) -> float:
        c = channel / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (linear(c) for c in rgb)
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883

    def f(t: float) -> float:
        return t ** (1 / 3) if t > 216 / 24389 else (24389 / 27 * t + 16) / 116

    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


_REFERENCE_LAB = [
    (name, rgb_to_lab(shade)) for name, shades in REFERENCE_COLOURS.items() for shade in shades
]


def simple_color_name(hex_color: str) -> str:
    """Choose the nearest reference shade in CIELAB and return its colour name."""
    lab = rgb_to_lab(hex_to_rgb(hex_color))
    return min(_REFERENCE_LAB, key=lambda item: dist(lab, item[1]))[0]
