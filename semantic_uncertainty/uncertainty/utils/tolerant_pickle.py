"""Load run pickles without torch installed (tensors become empty placeholders).

Usage: load_pickle(path)
"""
import pickle


class _Stub:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _TolerantUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            return _Stub


def load_pickle(path):
    with open(path, 'rb') as f:
        return _TolerantUnpickler(f).load()
