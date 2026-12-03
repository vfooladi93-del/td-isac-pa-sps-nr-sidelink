"""Lightweight pytest runner and shim for offline VM execution (supports mark.parametrize, approx, raises)."""
from __future__ import annotations

import importlib.util
import itertools
import sys
import time
import traceback
from pathlib import Path

import numpy as np


class _Approx:
    def __init__(self, expected, rel=None, abs=None):
        self.expected = np.asarray(expected, dtype=float)
        self.rel = 1e-6 if (rel is None and abs is None) else (rel or 0.0)
        self.abs = 1e-12 if (rel is None and abs is None) else (abs or 0.0)

    def __eq__(self, actual):
        actual = np.asarray(actual, dtype=float)
        return bool(np.allclose(actual, self.expected, rtol=self.rel, atol=self.abs))

    def __repr__(self):
        return f"approx({self.expected!r}, rel={self.rel}, abs={self.abs})"


def approx(expected, rel=None, abs=None):
    return _Approx(expected, rel=rel, abs=abs)


class _Mark:
    @staticmethod
    def parametrize(argnames, argvalues):
        names = [a.strip() for a in argnames.split(",")] if isinstance(argnames, str) else list(argnames)

        def decorator(fn):
            existing = getattr(fn, "_parametrize", [])
            fn._parametrize = [(names, list(argvalues))] + existing
            return fn

        return decorator


mark = _Mark()


class _RaisesContext:
    def __init__(self, exc_type):
        self.exc_type = exc_type

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            raise AssertionError(f"DID NOT RAISE {self.exc_type}")
        return issubclass(exc_type, self.exc_type)


def raises(exc_type):
    return _RaisesContext(exc_type)


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    paths = [a for a in argv if not a.startswith("-")] or ["tests"]
    files = []
    for p in paths:
        pp = Path(p)
        if pp.is_dir():
            files.extend(sorted(pp.glob("test_*.py")))
        elif pp.is_file():
            files.append(pp)
    passed = 0
    failed = 0
    t0 = time.time()
    sys.path.insert(0, str(Path.cwd()))
    for f in files:
        spec = importlib.util.spec_from_file_location(f.stem, f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in sorted(dir(mod)):
            if not name.startswith("test_"):
                continue
            fn = getattr(mod, name)
            if not callable(fn):
                continue
            p_specs = getattr(fn, "_parametrize", [])
            if not p_specs:
                cases = [{}]
            else:
                combos = list(itertools.product(*[vals for _, vals in p_specs]))
                cases = []
                for combo in combos:
                    kw = {}
                    for (names, _), val in zip(p_specs, combo):
                        if len(names) == 1:
                            kw[names[0]] = val
                        else:
                            for n, v in zip(names, val):
                                kw[n] = v
                    cases.append(kw)
            for kw in cases:
                try:
                    fn(**kw)
                    passed += 1
                    sys.stdout.write(".")
                    sys.stdout.flush()
                except Exception:
                    failed += 1
                    sys.stdout.write("F")
                    sys.stdout.flush()
                    print(f"\nFAILED {f}::{name}({kw})")
                    traceback.print_exc()
    dt = time.time() - t0
    print(f"\n{passed} passed, {failed} failed in {dt:.2f}s")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
