"""python -m planar_arm configs/<name>.toml [--out folder] [--jobs N]"""
import argparse

from .bench import load_config, run


def main():
    parser = argparse.ArgumentParser(description="Run a planar arm benchmark from a TOML config")
    parser.add_argument("config")
    parser.add_argument("--out", help="output folder (default: runs/<name>)")
    parser.add_argument("--jobs", type=int, default=1,
                        help="parallel processes, one thread each (default 1: one process with `threads`)")
    args = parser.parse_args()
    run(load_config(args.config), args.out, jobs=args.jobs)


if __name__ == "__main__":
    main()
