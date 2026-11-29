"""experiments/sweep_phase_diagram.py on a tier's evaluation episodes from --first-episode on.

    python experiments/sweep_phase_offset.py --first-episode 1100 --tier test --episodes 200 ... (every other argument as the sweep's)

Claim A's second held-out test (arena/2026-11-29-claim-a-second-test-outcome.md, D6) needs fresh test-tier episodes,
eval_seed(1100 + e), disjoint from the first test's eval_seed(1000 + e). The sweep itself always starts at its tier's
first seed, and the first test's preregistrations pin its bytes by SHA-256, so it is left unchanged and run here with
its tier narrowed to start at --first-episode: every rule it applies (the seed-file check, the test-tier guards, the
episode count, the report) is its own. The report's `evaluation_episode_seeds` lists the episodes used. The seed-file
check still runs against the full tier, so no other tier's seeds can enter.
"""

import argparse
import sys
from pathlib import Path

import sweep_phase_diagram as sweep
from train_agent import ROOT, check_seed_file, load_tiers


def _split(argv: list[str]) -> tuple[int | None, list[str]]:
    """--first-episode's value, and the remaining arguments for the sweep."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--first-episode", type=int)
    known, rest = parser.parse_known_args(argv)
    return known.first_episode, rest


def main(argv: list[str] | None = None) -> int:
    first, rest = _split(sys.argv[1:] if argv is None else argv)
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--tier", required=True)
    probe.add_argument("--episodes", type=int, default=20)
    probe.add_argument("--seeds-file", type=Path, default=ROOT / "seeds.yaml")
    known, _ = probe.parse_known_args(rest)
    full = load_tiers(known.seeds_file)
    if known.tier not in full:
        print(f"sweep_phase_offset.py: error: unknown tier {known.tier!r}", file=sys.stderr)
        return 2
    tier = full[known.tier]
    start = tier.start if first is None else first
    if not tier.start <= start <= tier.stop - known.episodes:
        print(f"sweep_phase_offset.py: error: --first-episode {start} with --episodes {known.episodes} leaves the "
              f"{known.tier} tier [{tier.start}, {tier.stop - 1}]", file=sys.stderr)  # fmt: skip
        return 2

    def narrowed(path: Path) -> dict[str, range]:
        tiers = load_tiers(path)
        return {**tiers, known.tier: range(start, tiers[known.tier].stop)}

    def checked(parser, tier_name, _narrowed_tier, seeds_file):  # the full tier, as the sweep would check it unnarrowed
        check_seed_file(parser, tier_name, load_tiers(seeds_file)[tier_name], seeds_file)

    sweep.load_tiers, sweep.check_seed_file = narrowed, checked
    sys.argv = [str(Path(sweep.__file__).name), *rest]
    return sweep.main()


if __name__ == "__main__":
    sys.exit(main())
