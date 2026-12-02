from rg5.rq4.steer import is_decision


def test_decision_points():
    assert is_decision("self.", "foo")
    assert is_decision("self", ".foo")
    assert is_decision("obj().", "bar")
    assert is_decision("a[0].", "_x")
    assert not is_decision("x = ", "foo")
    assert not is_decision("1.", "5")
    assert not is_decision("# end.", " The")
