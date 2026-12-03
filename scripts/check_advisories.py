"""Check exact Python pins against PyPI release-specific advisory metadata."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen


def check(pin):
    name, version = pin.split("==")
    try:
        with urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=25) as response:
            data = json.load(response)
        return [v["id"] for v in data["vulnerabilities"] if not v.get("withdrawn")]
    except (OSError, ValueError, KeyError) as error:
        return [f"incomplete lookup ({type(error).__name__})"]


def main():
    pins = sorted({line.strip() for path in Path(".").glob("requirements-*.lock")
                   for line in path.read_text(encoding="utf-8-sig").splitlines()
                   if line.strip() and not line.lstrip().startswith("#")})
    if not pins:
        raise RuntimeError("Missing platform locks")
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = dict(zip(pins, pool.map(check, pins)))
    issues = {k: v for k, v in results.items() if v}
    print(json.dumps({"unique_pins": len(pins), "requires_review": issues}, indent=2))
    return bool(issues)


if __name__ == "__main__":
    raise SystemExit(main())
