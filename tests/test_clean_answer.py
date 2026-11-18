"""v1_rc43: the clean-answer deduction, decided by code from the answer text: a bare line over the audience's limit, and a bare
engine number in a beginner answer. The examples are from the clean_answer study of the development runs."""

import pytest

from bench.config import CleanAnswerRules, load_bench
from bench.grading.clean import bare_lines, clean_deduction, engine_number

RULES = load_bench().clean_answer


def _longest(text: str) -> int:
    return max((plies for plies, _, _ in bare_lines(text=text)), default=0)


@pytest.mark.parametrize(("text", "plies"), [
    ("1.e4 e5 2.Nf3 Nc6 3.Bb5 a6", 6),
    ("32.Rd4 Rc8+ 33.Kd2 Rc2+ 34.Ke3", 5),
    ("1.e4 (+0.3) e5 (−0.2) 2.Nf3! Nc6?!", 4),  # evaluations in brackets and annotations do not break a line
    ("1.e4 e5\n2.Nf3 Nc6\n3.Bb5 a6", 6),  # nor does a wrapped line whose numbers continue
    ("1…e5 2.Nf3 Nc6 3.Bb5 a6 4.Ba4", 6),
    # lists are not lines (the code review's cases): commas, squares, numbered and bulleted candidates, tables, sentences
    ("e4, e5, (Nf3) Nc6!", 2),  # only "(Nf3) Nc6" is unbroken
    ("Plan: e4, d4, Nf3, Bd3, O-O, Re1", 1),
    ("Good moves here: Nf3, d4, c4, g3, b3, e4.", 1),
    ("Your knight wants the dark squares (c5, d4, e3, f2, g1, h2) and the light ones.", 0),
    ("the squares c5 d4 e3 f2 g1 h2", 0),  # bare squares with no move number
    ("Candidates:\n1. Nf3\n2. d4\n3. c4\n4. g3\n5. b3\n6. e4", 1),
    ("Candidates: 1. Nf3 2. d4 3. c4 4. g3", 1),
    ("• Nf3\n• d4\n• c4\n• g3\n• b3\n• e4", 1),
    ("| Move | Eval |\n|---|---|\n| Nf3 | +0.3 |\n| d4 | +0.2 |\n| c4 | +0.1 |\n| g3 | 0.0 |", 1),
    ("The best move is e4. e5 is fine too.", 0),  # bare squares, split by a full stop
    ("1...Kf7 2.Qh5+ g6", 3),
    ("Kf2 → e2 → d3", 1),  # an arrow does not link moves
    ("Kf2 -> e2 -> d3", 1),
    ("g2–f3–e4", 0),  # nor does a dash (and lone squares are not lines)
    ("g2—f3—e4", 0),
    ("g2-f3-e4", 1),
    ("1.e4 e5 2.Nf3 and then Nc6 3.Bb5", 3),  # a word breaks it
    ("1.e4 e5\n\n2.Nf3 Nc6", 2),  # so does a blank line
    ("| 20.e5? | ...Nxg4! |\n| 20.f4? | ...Nxg4! |\n| 20.Nd5? | ...exd5! |", 1),  # and a table cell boundary: DeepSeek ap_0028's candidate table
    ("20.e5 Nxg4 | 21.f4 Ne3", 2),
    ("White is better.", 0),
])
def test_the_longest_bare_line_counts_plies_with_no_words_arrows_or_dashes_between_them(text: str, plies: int) -> None:
    assert _longest(text) == plies


def test_each_ply_over_the_limit_costs_one_point_beginner_five_club_eight() -> None:
    six = "1.e4 e5 2.Nf3 Nc6 3.Bb5 a6"
    beginner = clean_deduction(text=six, audience="beginner", rules=RULES)
    assert (beginner.longest_bare_line, beginner.bare_line_limit, beginner.bare_line_points, beginner.points) == (6, 5, 1.0, 1.0)
    assert beginner.bare_line == "e4 e5 2.Nf3 Nc6 3.Bb5 a6"
    club = clean_deduction(text=six, audience="club", rules=RULES)
    assert (club.bare_line_limit, club.bare_line_points, club.points) == (8, 0.0, 0.0)
    ten = "93. Kg7 Kxg5 94. Kxh7 f4 95. Kg7 f3 96. h7 f2 97. h8=Q f1=Q"  # Ziuk mj_0017, club: 10 plies, 2 over
    assert clean_deduction(text=ten, audience="club", rules=RULES).points == 2.0
    advanced = clean_deduction(text=ten, audience="advanced", rules=RULES)
    assert (advanced.bare_line_limit, advanced.points) == (8, 2.0)


def test_the_bare_line_deduction_is_capped_at_five() -> None:
    fifteen = "1...bxc4 2.bxc4 Kf4 3.c5 Ke5 4.Kg2 Kd5 5.Kf3 Kxc5 6.Ke4 Kc4 7.Ke3 Kc3 8.Kf2 Kd2"
    found = clean_deduction(text=fifteen, audience="club", rules=RULES)
    assert found.longest_bare_line == 15 and (found.bare_line_points, found.points) == (5.0, 5.0)


def test_only_the_longest_line_counts() -> None:
    two = "1.e4 e5 2.Nf3 Nc6 3.Bb5 a6 4.Ba4 is the main line. Another: 1.d4 d5 2.c4 e6 3.Nc3 Nf6 4.Bg5"
    assert clean_deduction(text=two, audience="beginner", rules=RULES).bare_line_points == 2.0


@pytest.mark.parametrize("text", [
    "White is better, about +1.23.",
    "Black is −0.8 here.",
    "Black is -0.8 here.",
    "The engine says +5.5 by the engine.",
    "roughly +3",
    "a 30 cp edge",
    "the evaluation is 1.5 for White",
    "White's engine score: 2.40",
    "±0.5",
    "Evaluation before: about +5.66",
    "(+1) for White",
    "the engine puts it at roughly −0.7 pawns for Black",  # Qwen ap_0103: a decimal in pawns is an evaluation
])
def test_a_bare_engine_number_is_found(text: str) -> None:
    assert engine_number(text=text) is not None


@pytest.mark.parametrize("text", [
    "The game ended 1-0.",
    "After 23. Qh3 White wins.",
    "White is a pawn up and clearly better.",
    "Play the king to e2-e3.",
    "Two rooks for a queen.",
    # the code review's false positives: versions, results, move numbers, counts, shares and units
    "The engine (Stockfish 17.1) agrees.",
    "Stockfish 16.1 engine at depth 20",
    "The score was 1.5 to 0.5.",
    "Score: 2.5/3",
    "score after move 12.5",
    "the engine shows 23.Qh3",
    "You are up +2 pawns here.",
    "a +3 material lead",
    "Material: +1",
    "Win rate +5%",
    "temperature -5 degrees",
    "3+2 blitz",
])
def test_ordinary_text_has_no_engine_number(text: str) -> None:
    assert engine_number(text=text) is None


def test_an_engine_number_costs_five_points_in_a_beginner_answer_only() -> None:
    text = "White is clearly better (+3.3): put the rook on the open file."
    beginner = clean_deduction(text=text, audience="beginner", rules=RULES)
    assert (beginner.engine_number, beginner.engine_number_points, beginner.points) == ("+3.3", 5.0, 5.0)
    club = clean_deduction(text=text, audience="club", rules=RULES)
    assert (club.engine_number, club.engine_number_points, club.points) == (None, 0.0, 0.0)


def test_the_total_clean_deduction_is_capped_at_five() -> None:
    # DeepSeek ap_0101 (beginner): "+5.5" and a 9-ply line, 4 over: 5 + 4 is capped at 5
    text = "White is winning, +5.5 by the engine. 32.Rd4 Rc8+ 33.Kd2 Rc2+ 34.Ke3 Rc3+ 35.Kxe4 Rc4 36.Kxd4"
    found = clean_deduction(text=text, audience="beginner", rules=RULES)
    assert (found.longest_bare_line, found.bare_line_points, found.engine_number_points, found.points) == (9, 4.0, 5.0, 5.0)


def test_the_weights_come_from_the_configuration() -> None:
    gentle = RULES.model_copy(update={"bare_line_per_ply": 0.5, "beginner_engine_number": 2.0, "cap": 3.0})
    text = "Black is −0.8. 1.e4 e5 2.Nf3 Nc6 3.Bb5 a6 4.Ba4 Nf6"
    found = clean_deduction(text=text, audience="beginner", rules=gentle)
    assert (found.bare_line_points, found.engine_number_points, found.points) == (1.5, 2.0, 3.0)


def test_every_audience_needs_a_line_limit() -> None:
    with pytest.raises(ValueError, match="missing advanced"):
        CleanAnswerRules(bare_line_max_plies={"beginner": 5, "club": 8}, bare_line_per_ply=1.0, bare_line_cap=5.0, beginner_engine_number=5.0, cap=5.0)  # type: ignore[arg-type]
