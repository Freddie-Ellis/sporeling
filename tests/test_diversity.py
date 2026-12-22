"""The diversity measure agrees with cases that can be worked out by hand."""

from pathlib import Path

import numpy as np
import pytest

from sporeling.diversity import FULL_RANGE, body_types, founders_of, measure_round


def test_copies_of_one_body_count_as_one() -> None:
    assert body_types(np.ones((50, 5))) == pytest.approx(1)


def test_equally_common_and_very_different_bodies_are_counted() -> None:
    assert body_types(np.repeat(100.0 * np.arange(4)[:, None], 25, axis=0)) == pytest.approx(4)


def test_a_rare_body_counts_for_less() -> None:
    traits = np.array([[0.0]] * 90 + [[100.0]] * 10)
    assert body_types(traits) == pytest.approx(1 / (0.9**2 + 0.1**2))


def test_lines_are_followed_back_to_founders() -> None:
    parents = {10: 1, 11: 10, 12: 11, 13: 2}
    assert founders_of([12, 11], parents) == {1}
    assert founders_of([12, 13], parents) == {1, 2}


def test_a_round_is_read_in_groups(tmp_path: Path) -> None:
    path = tmp_path / "births.csv"
    rows = [f"{step},{10 + step},{step % 2}," + ",".join(["0.5"] * len(FULL_RANGE)) for step in range(5)]
    path.write_text("\n".join(["step,id,parent," + ",".join(FULL_RANGE), *rows]), encoding="utf-8")
    found = measure_round(path, group=2)
    assert [(part.step, part.lines) for part in found] == [(1, 2), (3, 2)]  # the odd one left over is not measured
    assert found[0].body_types == pytest.approx(1)
