"""Create synthetic analysis inputs containing generated IDs and conditions."""
import argparse
from pathlib import Path

from portable_analysis import create_fixtures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    create_fixtures(output)
    print(f"Created synthetic inputs in {output}")


if __name__ == "__main__":
    main()
