import math
import unittest

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src.utils.scale_detection import detect_bar, finalize, parse_mm, source_of


class ParseMmTests(unittest.TestCase):
    def test_legend_values(self):
        cases = {
            "0.5 mm": 0.5,
            "0 5 mm": 0.5,
            "05mm": 0.5,
            "0. 2 mm": 0.2,  # two separators between the digits
            "0 . 2 mm": 0.2,
            "1.00 mm": 1.0,
            "2,0 mm": 2.0,
            "Imm": 1.0,  # OCR reads "1" as "I"
            "10 mm": 1.0,  # extra zero from a misread unit
            "0.5 rnm": 0.5,  # misread unit
            "500 um": 0.5,  # micrometres
            "200 um": 0.2,
            "200 µm": 0.2,  # micro sign
            "200 μm": 0.2,  # Greek mu
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertAlmostEqual(parse_mm(text), expected)

    def test_unreadable_legends_are_nan(self):
        for text in ["", "mm", "22 mm", "1.5 mm", "05 um", "scale"]:
            with self.subTest(text=text):
                self.assertTrue(math.isnan(parse_mm(text)))


class SourceOfTests(unittest.TestCase):
    def test_leading_letters(self):
        self.assertEqual(source_of("casent0102556_p_1.jpg"), "casent")
        self.assertEqual(source_of("ecofog-it14-0062-82_p_1.jpg"), "ecofog")

    def test_no_lowercase_prefix_gives_none(self):
        self.assertIsNone(source_of("CASENT0102556_p_1.jpg"))
        self.assertIsNone(source_of("0123.jpg"))


class DetectBarTests(unittest.TestCase):
    def test_finds_a_drawn_bar(self):
        im = Image.new("L", (400, 300), 255)
        ImageDraw.Draw(im).rectangle(
            (100, 270, 219, 273), fill=0
        )  # 120 px dark bar near the bottom
        bar = detect_bar(im, "casent")
        self.assertIsNotNone(bar)
        self.assertAlmostEqual(
            bar["x1"], 100, delta=2
        )  # the morphology may trim a pixel at the ends
        self.assertAlmostEqual(bar["len_px"], 120, delta=2)
        self.assertAlmostEqual(bar["y"], 271.5, delta=2)

    def test_tiny_and_blank_images(self):
        for size in [(10, 10), (1, 1), (24, 300)]:
            with self.subTest(size=size):
                self.assertIsNone(detect_bar(Image.new("L", size, 255)))


class FinalizeTests(unittest.TestCase):
    def test_accepts_only_values_seen_in_the_source(self):
        annotations = pd.DataFrame(
            dict(
                image=["casent1.jpg", "casent2.jpg", "antweb1.jpg"],
                scale=[0.5, 1.0, 0.2],
            )
        )
        table = pd.DataFrame(
            dict(
                image=[
                    "casent3.jpg",
                    "casent4.jpg",
                    "antweb2.jpg",
                    "blf1.jpg",
                    "casent5.jpg",
                ],
                len_px=[100.0, 100.0, 100.0, 100.0, np.nan],
                legend_raw=["0.5 mm", "0.2 mm", "0. 2 mm", "1 mm", None],
            )
        )
        out = finalize(table, annotations).set_index("image")
        self.assertEqual(
            out.check.to_dict(),
            {
                "casent3.jpg": False,
                "casent4.jpg": True,
                "antweb2.jpg": False,
                "blf1.jpg": False,
                "casent5.jpg": True,
            },
        )
        self.assertEqual(out.at["antweb2.jpg", "px_per_mm"], 500.0)
        self.assertTrue(math.isnan(out.at["casent4.jpg", "px_per_mm"]))
        self.assertEqual(out.at["blf1.jpg", "source"], "blf")


if __name__ == "__main__":
    unittest.main()
