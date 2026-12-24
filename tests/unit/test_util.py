from cxplain import util


def test_get_resource_string():
    text = util.get_resource_string("version.py")
    raw = util.get_resource_string("version.py", decode=False)
    assert "__version__ = " in text
    assert isinstance(raw, bytes)
    assert b"__version__ = " in raw
