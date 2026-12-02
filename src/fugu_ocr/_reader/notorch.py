NEED = "this option needs PyTorch: pip install torch"

class NeedTorch(ImportError): pass

class _Decorator:
    def __call__(s, f): return f
    def __enter__(s): raise NeedTorch(NEED)
    def __exit__(s, *e): return False

class _Placeholder(type):
    def __getattr__(cls, name):
        if name.startswith("__"): raise AttributeError(name)
        return _Placeholder(name, (), {})
    def __call__(cls, *a, **k):
        if cls.__name__ in ("no_grad", "inference_mode") and not a and not k: return _Decorator()
        raise NeedTorch(NEED)

torch = _Placeholder("torch", (), {}); nn = torch.nn; F = nn.functional
