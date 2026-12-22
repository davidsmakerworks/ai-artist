# MIT License

# Copyright (c) 2023 David Rice

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import logging

from functools import lru_cache
from pathlib import Path

import pygame

from log_config import get_logger_name

logger = logging.getLogger(get_logger_name())

# Shared palette
BACKGROUND_COLOR = (18, 18, 20)
TEXT_COLOR = (236, 231, 223)
MUTED_COLOR = (154, 149, 141)
ACCENT_COLOR = (201, 169, 110)
PANEL_COLOR = (28, 28, 32, 250)
PANEL_BORDER_COLOR = (62, 60, 58)
DIM_COLOR = (8, 8, 10, 185)

PANEL_PADDING = 56
PANEL_RADIUS = 24
LABEL_SIZE = 24
LABEL_SPACING = 5
CAPTION_SIZE = 40


@lru_cache(maxsize=128)
def get_font(name: str, size: int) -> pygame.font.Font:
    """
    Load a font by name and size.

    Names ending in .ttf or .otf are font files, resolved relative to this
    module's directory. Anything else is treated as a system font name.
    """
    if name.lower().endswith((".ttf", ".otf")):
        font_path = Path(__file__).resolve().parent / name
        try:
            return pygame.font.Font(str(font_path), size)
        except (OSError, pygame.error) as e:
            logger.error(f"Could not load font {font_path}, using default font: {e}")
            return pygame.font.Font(None, size)

    return pygame.font.SysFont(name, size)


def wrap_text(
    font: pygame.font.Font, text: str, max_width: int, hanging_indent: int = 0
) -> list[str]:
    """
    Word-wrap text to max_width pixels. Lines after the first are given
    hanging_indent fewer pixels, to leave room for the caller to indent them.
    """
    lines = []
    line = ""

    for word in text.split():
        candidate = f"{line} {word}" if line else word
        available_width = max_width - (hanging_indent if lines else 0)

        if line and font.size(candidate)[0] > available_width:
            lines.append(line)
            line = word
        else:
            line = candidate

    lines.append(line)

    return lines


def render_spaced_text(
    font: pygame.font.Font, text: str, color: tuple, spacing: int
) -> pygame.Surface:
    """
    Render text with extra spacing between letters.
    """
    glyphs = [font.render(char, True, color) for char in text]
    width = sum(g.get_width() for g in glyphs) + spacing * (len(glyphs) - 1)

    surface = pygame.Surface((width, font.get_linesize()), pygame.SRCALPHA)

    x_pos = 0
    for glyph in glyphs:
        surface.blit(glyph, (x_pos, 0))
        x_pos += glyph.get_width() + spacing

    return surface


class ArtistCreation:
    """
    Class representing a full "creation" by the A.R.T.I.S.T. system, i.e., the image
    and its corresponding verse.
    """

    def __init__(
        self,
        img: pygame.Surface,
        verse_lines: list[str],
        prompt: str,
        is_daydream: bool,
    ) -> None:
        self.img = img
        self.verse_lines = verse_lines
        self.prompt = prompt
        self.is_daydream = is_daydream


class ArtistCanvas:
    """
    Class representing the visible surface on which the ArtistCreation object
    will be rendered.
    """

    def __init__(
        self,
        width: int,
        height: int,
        horiz_margin: int,
        vert_margin: int,
        verse_font_name: str,
        verse_font_max_size: int,
        verse_line_spacing: int,
        verse_font_min_size: int,
        verse_margin: int,
    ) -> None:
        self._width = width
        self._height = height

        self._horiz_margin = horiz_margin
        self._vert_margin = vert_margin

        self._verse_font_name = verse_font_name
        self._verse_font_max_size = verse_font_max_size
        self._verse_line_spacing = verse_line_spacing
        self._verse_font_min_size = min(verse_font_min_size, verse_font_max_size)
        self._verse_margin = verse_margin

        self._surface = pygame.Surface(size=(width, height))
        self.clear()

    def _layout_verse(
        self, verse_lines: list[str], font_size: int, max_width: int
    ) -> tuple[list[tuple[str, int, int]], int, int, bool]:
        """
        Lay out the verse at the given font size.

        Returns a list of (text, x offset, y offset) rows, the width and height
        of the whole block, and whether any line had to be wrapped.
        """
        font = get_font(self._verse_font_name, font_size)
        row_height = font.get_linesize() + self._verse_line_spacing
        # Continuation lines are indented so they don't read as new lines of verse
        indent = font_size

        rows = []
        block_width = 0
        y_pos = 0
        wrapped = False

        for verse_line in verse_lines:
            if not verse_line:
                # Stanza break
                y_pos += row_height * 2 // 3
                continue

            parts = wrap_text(font, verse_line, max_width, hanging_indent=indent)

            if len(parts) > 1:
                wrapped = True

                # Narrow the wrap for as long as it doesn't add another line, so
                # that a single word isn't left stranded on the last one
                for width in range(max_width - 10, max_width // 2, -10):
                    balanced = wrap_text(font, verse_line, width, hanging_indent=indent)
                    if len(balanced) > len(parts):
                        break
                    parts = balanced

            for i, part in enumerate(parts):
                x_pos = indent if i > 0 else 0
                rows.append((part, x_pos, y_pos))
                block_width = max(block_width, x_pos + font.size(part)[0])
                y_pos += row_height

        return rows, block_width, y_pos - self._verse_line_spacing, wrapped

    @property
    def surface(self) -> pygame.Surface:
        return self._surface

    def clear(self) -> None:
        self._surface.fill(BACKGROUND_COLOR)

    def render_creation(self, creation: ArtistCreation, img_side: str) -> None:
        self.clear()

        img_width = creation.img.get_width()
        column_width = self._width - img_width - self._horiz_margin

        if img_side.lower() == "left":
            img_x = self._horiz_margin
            column_x = img_x + img_width
        elif img_side.lower() == "right":
            img_x = self._width - self._horiz_margin - img_width
            column_x = 0
        else:
            raise ValueError("img_side must be either 'left' or 'right'")

        # Draw the image
        self._surface.blit(source=creation.img, dest=(img_x, self._vert_margin))

        verse_lines = "\n".join(creation.verse_lines).strip().split("\n")
        max_width = column_width - self._verse_margin * 2
        max_height = self._height - self._vert_margin * 2

        # Shrink slightly to keep lines whole, but wrap long lines rather than
        # going below the minimum size. Only go smaller if the verse is too tall.
        font_size = self._verse_font_max_size
        while True:
            rows, block_width, block_height, wrapped = self._layout_verse(
                verse_lines, font_size, max_width
            )
            too_tall = block_height > max_height
            can_avoid_wrap = wrapped and font_size > self._verse_font_min_size

            if not (too_tall or can_avoid_wrap) or font_size <= 12:
                break

            font_size -= 2

        font = get_font(self._verse_font_name, font_size)
        block_x = column_x + (column_width - block_width) // 2
        block_y = (self._height - block_height) // 2

        for text, x_offset, y_offset in rows:
            self._surface.blit(
                font.render(text, True, TEXT_COLOR),
                (block_x + x_offset, block_y + y_offset),
            )


class StatusScreen:
    """
    Class representing the status screen displayed when A.R.T.I.S.T. is
    waiting for input or generating a new creation.
    """

    def __init__(
        self,
        width: int,
        height: int,
        font_name: str,
        heading1_size: int,
        heading2_size: int,
        status_size: int,
        status_detail_size: int,
        message_font_name: str,
    ) -> None:
        self._width = width
        self._height = height
        self._font_name = font_name
        self._heading1_size = heading1_size
        self._heading2_size = heading2_size
        self._status_size = status_size
        self._status_detail_size = status_detail_size
        self._message_font_name = message_font_name

        self._surface = pygame.Surface(size=(width, height))

    @property
    def surface(self) -> pygame.Surface:
        return self._surface

    def _blit_centered(self, source: pygame.Surface, y_pos: int) -> None:
        self._surface.blit(source, ((self._width - source.get_width()) // 2, y_pos))

    def render_status(self, text: str, detail: str | None = None) -> None:
        self._surface.fill(BACKGROUND_COLOR)

        # Wordmark, tagline, and accent rule
        font = get_font(self._font_name, self._heading1_size)
        wordmark = render_spaced_text(
            font, "A.R.T.I.S.T.", TEXT_COLOR, self._heading1_size // 6
        )
        y_pos = self._height // 10
        self._blit_centered(wordmark, y_pos)
        y_pos += wordmark.get_height() + self._heading2_size // 2

        font = get_font(self._font_name, self._heading2_size)
        tagline = font.render(
            "Autonomous Reflective Transformative Intelligence with Sentient Tendencies",
            True,
            MUTED_COLOR,
        )
        self._blit_centered(tagline, y_pos)
        y_pos += tagline.get_height() + self._heading2_size

        rule_width = 96
        pygame.draw.rect(
            self._surface,
            ACCENT_COLOR,
            ((self._width - rule_width) // 2, y_pos, rule_width, 2),
        )

        # The status message is the focus of the screen
        font = get_font(self._message_font_name, self._status_size)
        status_surface = font.render(text, True, TEXT_COLOR)
        y_pos = (self._height - status_surface.get_height()) // 2
        self._blit_centered(status_surface, y_pos)

        if detail:
            y_pos += status_surface.get_height() + self._status_detail_size // 2
            font = get_font(self._message_font_name, self._status_detail_size)
            self._blit_centered(font.render(detail, True, MUTED_COLOR), y_pos)


def update_display(
    display_surface: pygame.Surface, content_surface: pygame.Surface
) -> None:
    display_surface.blit(content_surface, (0, 0))
    pygame.display.update()


def show_status_screen(
    surface: pygame.Surface,
    text: str,
    status_screen_obj: StatusScreen,
    detail: str | None = None,
) -> None:
    status_screen_obj.render_status(text, detail)
    update_display(surface, status_screen_obj.surface)


def _create_panel(width: int, height: int) -> pygame.Surface:
    panel = pygame.Surface((width, height), pygame.SRCALPHA)
    rect = panel.get_rect()
    pygame.draw.rect(panel, PANEL_COLOR, rect, border_radius=PANEL_RADIUS)
    pygame.draw.rect(
        panel, PANEL_BORDER_COLOR, rect, width=1, border_radius=PANEL_RADIUS
    )
    return panel


def get_text_panel(
    label: str,
    text: str,
    width: int,
    max_height: int,
    font_name: str,
    font_size: int,
    label_font_name: str,
    footer: str | None = None,
) -> pygame.Surface:
    """
    Build an overlay panel with a small label, word-wrapped text, and an
    optional footer. The panel is as tall as its contents, and the text shrinks
    if needed to stay within max_height.
    """
    label_font = get_font(label_font_name, LABEL_SIZE)
    label_surface = render_spaced_text(
        label_font, label.upper(), ACCENT_COLOR, LABEL_SPACING
    )
    footer_surface = label_font.render(footer, True, MUTED_COLOR) if footer else None

    gap = LABEL_SIZE
    fixed_height = PANEL_PADDING * 2 + label_surface.get_height() + gap
    if footer_surface:
        fixed_height += gap + footer_surface.get_height()

    while True:
        font = get_font(font_name, font_size)
        lines = wrap_text(font, text, width - PANEL_PADDING * 2)
        height = fixed_height + len(lines) * font.get_linesize()

        if height <= max_height or font_size <= 12:
            break

        font_size -= 2

    panel = _create_panel(width, height)

    y_pos = PANEL_PADDING
    panel.blit(label_surface, (PANEL_PADDING, y_pos))
    y_pos += label_surface.get_height() + gap

    for line in lines:
        panel.blit(font.render(line, True, TEXT_COLOR), (PANEL_PADDING, y_pos))
        y_pos += font.get_linesize()

    if footer_surface:
        panel.blit(footer_surface, (PANEL_PADDING, y_pos + gap))

    return panel


def get_qr_panel(
    qr_surface: pygame.Surface, caption: str, font_name: str
) -> pygame.Surface:
    """
    Build an overlay panel with a QR code above a caption. The code itself is
    left untouched, including its white quiet zone, so that it stays scannable.
    """
    font = get_font(font_name, CAPTION_SIZE)
    caption_surface = font.render(caption, True, TEXT_COLOR)
    gap = PANEL_PADDING // 2

    content_width = max(qr_surface.get_width(), caption_surface.get_width())
    panel = _create_panel(
        content_width + PANEL_PADDING * 2,
        PANEL_PADDING * 2 + qr_surface.get_height() + gap + caption_surface.get_height(),
    )

    y_pos = PANEL_PADDING
    for item in (qr_surface, caption_surface):
        panel.blit(item, ((panel.get_width() - item.get_width()) // 2, y_pos))
        y_pos += item.get_height() + gap

    return panel


def draw_overlay(display_surface: pygame.Surface, panel: pygame.Surface) -> None:
    """
    Dim whatever is on the display and draw the panel centered on top of it.
    """
    dimmer = pygame.Surface(display_surface.get_size(), pygame.SRCALPHA)
    dimmer.fill(DIM_COLOR)
    display_surface.blit(dimmer, (0, 0))
    display_surface.blit(panel, panel.get_rect(center=display_surface.get_rect().center))
    pygame.display.update()


def get_debug_log_surface(
    log_file: str,
    width: int,
    height: int,
    font_name: str,
    font_size: int,
    margin_size: int = 10,
    line_spacing: int = 2,
) -> pygame.Surface:
    surface = pygame.Surface((width, height))
    surface.fill(BACKGROUND_COLOR)

    font = get_font(font_name, font_size)
    line_height = font.size("A")[1] + line_spacing

    usable_height = height - (margin_size * 2)
    max_lines = usable_height // line_height

    try:
        with open(log_file, "r") as f:
            all_lines = f.readlines()
    except OSError:
        all_lines = [f"Could not open {log_file}"]

    lines_to_show = [l.rstrip("\n") for l in all_lines[-max_lines:]]

    y_pos = margin_size
    for line in lines_to_show:
        line_surface = font.render(line, True, TEXT_COLOR)
        surface.blit(line_surface, (margin_size, y_pos))
        y_pos += line_height

    return surface


def draw_hourglass_indicator(
    disp_surface: pygame.Surface,
    poem_side: str,
    display_width: int,
    display_height: int,
) -> None:
    """
    Draw a small hourglass icon in the lower corner on the poem side to signal
    that background processing is underway and input is temporarily blocked.
    """
    size = 128
    margin = 16
    pad = 14

    x = (display_width - size - margin) if poem_side == "right" else margin
    y = display_height - size - margin

    pygame.draw.rect(disp_surface, (20, 20, 20), (x, y, size, size))
    cx = x + size // 2
    cy = y + size // 2
    neck_w = 5   # half-width of the waist in pixels
    cap_h = 9    # height of the flat top/bottom caps
    color = (220, 220, 220)
    dark = (20, 20, 20)

    # Single 6-point polygon: two cones joined by a narrow waist
    body_top = y + pad + cap_h
    body_bot = y + size - pad - cap_h
    pygame.draw.polygon(disp_surface, color, [
        (x + pad,        body_top),
        (x + size - pad, body_top),
        (cx + neck_w,    cy),
        (x + size - pad, body_bot),
        (x + pad,        body_bot),
        (cx - neck_w,    cy),
    ])

    # Flat caps at top and bottom — make it read as a physical container
    pygame.draw.rect(disp_surface, color, (x + pad, y + pad, size - 2 * pad, cap_h + 2))
    pygame.draw.rect(disp_surface, color, (x + pad, y + size - pad - cap_h - 2, size - 2 * pad, cap_h + 2))

    # Thin dark line separating each cap from its cone, for depth
    pygame.draw.rect(disp_surface, dark, (x + pad, y + pad + cap_h, size - 2 * pad, 3))
    pygame.draw.rect(disp_surface, dark, (x + pad, y + size - pad - cap_h - 3, size - 2 * pad, 3))

    pygame.draw.rect(disp_surface, color, (x, y, size, size), 2)
    pygame.display.update()
