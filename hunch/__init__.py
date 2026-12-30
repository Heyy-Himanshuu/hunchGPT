"""hunch — a language model built from scratch."""
__version__ = "0.1.0"


def __getattr__(name):
    # `from hunch import load, reply` without importing torch for every submodule
    if name == "load":
        from hunch.hub import load
        return load
    if name == "reply":
        from hunch.post.chat import reply
        return reply
    raise AttributeError(name)
