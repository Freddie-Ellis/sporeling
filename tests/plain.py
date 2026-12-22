"""Settings that switch the ingredients off, so that a test of an older law sees only that law. `test_ingredients` tests them switched on."""

PLAIN: dict[str, float] = {
    "trickle": 1.0, "child_least": 0.5, "child_most": 0.5, "birth_energy": 0.6, "birth_growth": 0.7, "stick_strength": 0.0, "useful_waste": 0.0,
    "dark_growth": 0.0, "fake_smell": 0.0, "harm": 0.0, "season": 0.0, "slowest": 1.0, "mix": 0.0, "build_rate": 0.0, "limb_push": 0.0, "sever": 0.0,
}  # fmt: skip
