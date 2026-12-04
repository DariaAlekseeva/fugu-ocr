"""--format markdown on financial tables: one figure per cell, under the header it sits below."""
from fugu_ocr import markdown


def table(*lines):
    """lines: [(y, [(word, x0, x1), ...]), ...], each one reader line -> a page record with one Table block. Every word
    gets character boxes spread evenly over its width, as the reader's "chars" give them."""
    out, chars = [], []
    for n, (y, words) in enumerate(lines):
        for word, x0, x1 in words:
            w = (x1 - x0) / len(word)
            chars += [{"c": c, "box": [x0 + i * w, y, x0 + (i + 1) * w, y + 10], "line": n} for i, c in enumerate(word)]
        out.append({"text": " ".join(w for w, _, _ in words), "box": [words[0][1], y, words[-1][2], y + 10]})
    return {"page": 1, "text": "", "lines": out, "chars": chars, "blocks": [{"label": "Table", "lines": list(range(len(out)))}]}


def rows(record):
    return [line for line in markdown.page(record).splitlines() if not line.startswith("| ---")]


def test_a_header_spanning_two_value_columns_does_not_merge_them():
    """NVIDIA's 10-Q: "Three Months Ended" and the two dates under it close the white gap between the value columns."""
    record = table((76, [("Three", 439, 461), ("Months", 465, 494), ("Ended", 497, 519)]),
                   (88, [("Apr", 397, 410), ("26,", 413, 425), ("2026", 428, 444)]), (88, [("Apr", 513, 526), ("27,", 529, 541), ("2025", 545, 561)]),
                   (100, [("Revenue", 20, 51)]), (100, [("81,615", 447, 473)]), (100, [("44,062", 565, 591)]),
                   (112, [("Cost", 40, 56), ("of", 58, 64), ("revenue", 66, 98)]), (112, [("20,458", 448, 473)]), (112, [("17,394", 566, 591)]))
    assert rows(record)[3] == "| Cost of revenue | 20,458 | 17,394 |"


def test_a_dollar_sign_read_with_the_figure_before_it_starts_the_next_column():
    """NVIDIA's balance sheet: the reader puts 13,237 and the next column's $ in one line."""
    record = table((100, [("Revenue", 20, 51)]), (100, [("$", 365, 369)]), (100, [("81,615", 447, 473), ("$", 485, 489)]),
                   (100, [("44,062", 565, 591)]),
                   (112, [("Cost", 40, 56), ("of", 58, 64), ("revenue", 66, 98)]), (112, [("20,458", 448, 473)]), (112, [("17,394", 566, 591)]))
    assert rows(record)[0] == "| Revenue | $81,615 | $44,062 |"


def test_labels_keep_their_column_when_the_value_columns_are_unevenly_spaced():
    record = table((100, [("Widget", 40, 80)]), (100, [("3", 214, 220)]), (100, [("9.99", 500, 520)]),
                   (112, [("Gadget", 40, 80)]), (112, [("12", 208, 220)]), (112, [("19.99", 495, 520)]))
    assert rows(record)[0] == "| Widget | 3 | 9.99 |"


def test_a_lone_currency_sign_joins_the_figure_after_it():
    record = table((100, [("Revenue", 20, 51)]), (100, [("$", 365, 369)]), (100, [("81,615", 447, 473)]),
                   (112, [("Cost", 40, 56), ("of", 58, 64), ("revenue", 66, 98)]), (112, [("20,458", 448, 473)]))
    assert rows(record)[0] == "| Revenue | $81,615 |"


def test_a_typewritten_row_read_as_one_line_is_split_into_its_columns():
    """The 1969 H.4.1 scan: a whole row is one reader line, monospaced, signs set apart from their figures, no gap that
    runs through every row."""
    def typed(y, text):  # a monospaced line: 6 points a character, from x = 40
        words, x = [], 40.0
        for word in text.split(" "):
            if word:
                words.append((word, x, x + 6 * len(word)))
            x += 6 * (len(word) + 1)
        return (y, words)
    record = table(typed(100, "Bills                 17,533   -  50   +1,207"),
                   typed(112, "Notes                 30,046      --   +2,826"),
                   typed(124, "Total loans           53,195   - 342   +2,877"))
    assert rows(record) == ["| Bills | 17,533 | -50 | +1,207 |", "| Notes | 30,046 | -- | +2,826 |", "| Total loans | 53,195 | -342 | +2,877 |"]


def test_a_period_header_lands_over_its_column_not_its_neighbour():
    """The header is centred over the column, figures and $ together, so it starts left of the figures."""
    record = table((88, [("Apr", 397, 410), ("26,", 413, 425), ("2026", 428, 444)]), (88, [("Apr", 513, 526), ("27,", 529, 541), ("2025", 545, 561)]),
                   (100, [("Revenue", 20, 51)]), (100, [("$", 365, 369)]), (100, [("81,615", 447, 473)]), (100, [("$", 485, 489)]),
                   (100, [("44,062", 565, 591)]),
                   (112, [("Cost", 40, 56), ("of", 58, 64), ("revenue", 66, 98)]), (112, [("20,458", 448, 473)]), (112, [("17,394", 566, 591)]))
    assert rows(record)[0] == "|  | Apr 26, 2026 | Apr 27, 2025 |"
