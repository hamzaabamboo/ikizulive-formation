from __future__ import annotations

import pickletools
import sys

ALLOWED_PREFIXES = ("numpy", "chumpy", "scipy.sparse", "copy_reg", "copyreg", "__builtin__ object", "__builtin__ set", "builtins object", "builtins set", "_codecs encode")


def globals_in(path: str) -> set[str]:
    found: set[str] = set()
    strings: list[str] = []
    with open(path, "rb") as handle:
        for op, arg, _ in pickletools.genops(handle):
            if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "SHORT_BINSTRING", "BINSTRING", "STRING"):
                strings.append(str(arg))
            elif op.name == "GLOBAL":
                found.add(str(arg).replace("\n", " "))
            elif op.name == "STACK_GLOBAL" and len(strings) >= 2:
                found.add(f"{strings[-2]} {strings[-1]}")
    return found


def main() -> None:
    found = globals_in(sys.argv[1])
    bad = sorted(g for g in found if not g.startswith(ALLOWED_PREFIXES))
    print("pickle globals:", sorted(found))
    if bad:
        raise SystemExit(f"refusing pickle, unexpected globals: {bad}")


if __name__ == "__main__":
    main()
