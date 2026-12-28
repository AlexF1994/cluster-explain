import logging
from importlib.resources import files

logger = logging.getLogger(__package__)


def get_resource_string(path: str, decode: bool = True) -> str | bytes:
    """
    Load a resource file from the installed cxplain package.

    Args:
        path: Resource path relative to the cxplain package root.
        decode: Decode UTF-8 text if true; otherwise return the original bytes.

    Returns:
        str | bytes: Resource content in the requested representation.
    """
    content = files(__package__).joinpath(path).read_bytes()
    return content.decode(errors="ignore") if decode else content
