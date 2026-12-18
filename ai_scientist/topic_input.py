"""Resolve portable topic data references before contract compilation."""
from pathlib import Path
import os
import re

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ROOT / "ai_scientist" / "ideas" / "topic_seeds"
DATA_FILE = re.compile(r"\{DATA_ROOT\}/([A-Za-z0-9_.-]+\.h5ad)")


def data_root():
    directory = Path(os.getenv("AI_SCIENTIST_DATA_ROOT") or "data").expanduser()
    return (ROOT / directory).resolve()


def read_topic(path):
    text = Path(path).read_text(encoding="utf-8")
    if "{DATA_ROOT}" not in text:
        return text
    root = data_root()
    # The contract's file parser requires a single, unquoted absolute path.
    if any(char.isspace() or char in ("'", '"', chr(96)) for char in str(root)):
        raise ValueError("Set AI_SCIENTIST_DATA_ROOT to a path without spaces or quotes.")

    def bind(match):
        src = root / match.group(1)
        if not src.is_file() or not src.stat().st_size:
            raise FileNotFoundError(f"Missing or empty input: {src}. See docs/DATA.md.")
        return str(src)

    text = DATA_FILE.sub(bind, text)
    if "{DATA_ROOT}" in text:
        raise ValueError("Expected {DATA_ROOT}/filename.h5ad")
    return text


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect topic inputs without loading models or data.")
    parser.add_argument("--check", type=int, choices=range(1, 21), metavar="N",
                        help="Check the local file for one topic (1–20).")
    args = parser.parse_args()
    if args.check is not None:
        try:
            print(read_topic(SEEDS / f"seed_{args.check:02d}.md"))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    else:
        for seed in sorted(SEEDS.glob("seed_*.md")):
            contents = seed.read_text(encoding="utf-8")
            name, = DATA_FILE.findall(contents)
            print(seed.stem, name, contents.splitlines()[0].partition(":")[2].strip(), sep="\t")
