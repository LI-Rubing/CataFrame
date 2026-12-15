from cataframe.vlm import build_prompt, parse_segments


def test_prompt_has_rel4_classes_and_duration():
    prompt = build_prompt(123.456)
    assert "123.46 seconds" in prompt
    for phase in ("Rhexis", "Phacoemulsification", "Irrigation and aspiration", "Lens implantation"):
        assert phase in prompt
    assert '"segments"' in prompt


def test_parse_valid_and_invalid_segments():
    valid, invalid, error = parse_segments('{"segments":[{"phase_id":1,"start_sec":0,"end_sec":2}]}', 3)
    assert error is None and not invalid and valid[0]["phase_id"] == 1
    _, invalid, error = parse_segments("not json", 3)
    assert error is not None and invalid
