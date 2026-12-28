"""python -m planar_arm configs/<name>.toml [--out folder]"""
import argparse

from .bench import load_config, run


def main():
    parser = argparse.ArgumentParser(description="Run a planar arm benchmark from a TOML config")
    parser.add_argument("config")
    parser.add_argument("--out", help="output folder (default: runs/<name>)")
    args = parser.parse_args()
    run(load_config(args.config), args.out)


if __name__ == "__main__":
    main()
