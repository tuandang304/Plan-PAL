from plan_pal.bootstrap import program_shape, select_programs


def test_program_shape_ignores_names_and_numbers():
    assert program_shape("a = 3\nb = a * 2\nprint(b)") == program_shape("x = 10\ny = x * 7\nprint(y)")
    assert program_shape("a = 3\nprint(a + 1)") != program_shape("a = 3\nprint(a * 1)")


def test_select_programs_dedupes_prefers_short_and_diverse():
    c = [
        {"code": "x = 1\nprint(x + 2)", "gen_tokens": 10},
        {"code": "x = 1\nprint(x + 2)", "gen_tokens": 10},  # exact duplicate
        {"code": "y = 5\nprint(y + 9)", "gen_tokens": 12},  # same shape as the first
        {"code": "z = 1\nw = z + 2\nprint(w)", "gen_tokens": 20},  # different shape, longer
    ]
    got = select_programs(c, max_keep=2)
    assert [g["gen_tokens"] for g in got] == [10, 20]
    assert len(select_programs(c, max_keep=5)) == 3
    assert select_programs([], max_keep=2) == []
