import csv
import io
import unittest

from throw_score import FIELDS, demo, observations, score


def replay(data):
    return list(score(observations(io.StringIO(",".join(FIELDS) + "\n" + data))))


class TestThrowScore(unittest.TestCase):
    def test_same_scatter_and_start_at_move(self):
        adaptive = list(demo())
        frozen = list(demo(freeze_after_move=True))
        self.assertEqual(adaptive[:11], frozen[:11])
        self.assertIn("6/10", list(score(adaptive))[-1])
        self.assertIn("first confirmed hit: 5", list(score(adaptive))[-1])
        self.assertIn("0/10", list(score(frozen))[-1])

    def test_csv_round_trip(self):
        stream = io.StringIO()
        csv.writer(stream).writerows(demo())
        self.assertEqual(replay(stream.getvalue()), list(score(demo())))

    def test_bounce_out_and_occlusion(self):
        lines = replay("A,1,40,60,40,60,out\nA,2,40,60,,,unknown\nA,3,40,60,,,in")
        self.assertIn("unmeasured", lines[1])
        self.assertIn("1/3 confirmed in, 1 unknown", lines[-1])
        self.assertIn("first confirmed hit: 3", lines[-1])

    def test_ten_unknown_attempts_do_not_finalize(self):
        lines = replay("".join(f"A,{i},3,4,,,unknown\n" for i in range(1, 11)))
        self.assertIn("[pending]", lines[-1])

    def test_reject_invalid_input(self):
        row = "A,1,10,20,30,40,in\n"
        for data in (
            "", row + row, "A,2,1,1,,,out", "A,1,1,1,1,,out",
            "A,1,nan,1,,,out", "A,1,1,1,,,maybe",
            row + "B,1,1,1,,,in\n" + row,
            "".join(f"A,{i},1,1,,,out\n" for i in range(1, 12)),
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                replay(data)
