"""Load a data-grounded instance from data/instances/ and turn it into ToyConfig arguments.

Each entry is one directory holding instance.json: drug names, mechanism-class names,
class sizes and the drug-by-mechanism matrix C, all extracted from one measured source by
a script in experiments/data/ under the rule in decisions/2026-12-05-oc-mdp.md. Every entry
is validated on load, so a hand-edited file fails here and not inside a training run.

    python experiments/instances.py            # list the entries with their shape
    python experiments/instances.py <slug>     # one entry's class structure and matrix

experiments/train_agent.py takes `--instance <slug>`, which replaces its built-in block
instance with the loaded matrix and class sizes.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSTANCES = ROOT / "data" / "instances"
SCHEMA = 1


@dataclass(frozen=True)
class DataInstance:
    """One measured instance: drugs ordered by mechanism class, and C in [0, 1]."""

    slug: str
    drugs: tuple[str, ...]
    mechanisms: tuple[str, ...]
    class_sizes: tuple[int, ...]
    cross_resistance: tuple[tuple[float, ...], ...]
    unmeasured_mechanisms: tuple[str, ...]
    source: dict

    @property
    def n_drugs(self) -> int:
        return len(self.drugs)

    @property
    def n_mechanisms(self) -> int:
        return len(self.mechanisms)

    def toy_config_kwargs(self) -> dict:
        """The ToyConfig arguments this instance fixes. Everything else stays at the caller's choice."""
        return {"cross_resistance": self.cross_resistance}


def available() -> list[str]:
    """The slugs under data/instances/, sorted."""
    if not INSTANCES.is_dir():
        return []
    return sorted(path.name for path in INSTANCES.iterdir() if (path / "instance.json").is_file())


def load(slug: str) -> DataInstance:
    """Read and validate one entry. Raises ValueError on anything a training run would then have to trust."""
    path = INSTANCES / slug / "instance.json"
    if not path.is_file():
        raise ValueError(f"no instance {slug!r} in {INSTANCES}: have {', '.join(available()) or 'none'}")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema") != SCHEMA:
        raise ValueError(f"{path} has schema {record.get('schema')!r}, this loader reads {SCHEMA}")
    if record.get("slug") != slug:
        raise ValueError(f"{path} names itself {record.get('slug')!r} but sits in {slug!r}")

    mechanisms = tuple(record["mechanisms"])
    drugs = tuple(drug["code"] for drug in record["drugs"])
    sizes = tuple(record["class_sizes"])
    matrix = tuple(tuple(float(value) for value in row) for row in record["cross_resistance"])
    if len(set(drugs)) != len(drugs) or len(set(mechanisms)) != len(mechanisms):
        raise ValueError(f"{path}: drug codes and mechanism names must each be distinct")
    if len(matrix) != len(drugs) or any(len(row) != len(mechanisms) for row in matrix):
        raise ValueError(f"{path}: C is not {len(drugs)} drugs by {len(mechanisms)} mechanisms")
    if any(not 0.0 <= value <= 1.0 for row in matrix for value in row):
        raise ValueError(f"{path}: every entry of C must lie in [0, 1]")
    if len(sizes) != len(mechanisms) or sum(sizes) != len(drugs) or min(sizes) < 1:
        raise ValueError(f"{path}: class sizes {sizes} do not partition {len(drugs)} drugs into {len(mechanisms)} classes")

    assignment = [mechanisms.index(drug["mechanism"]) for drug in record["drugs"]]
    if assignment != sorted(assignment):
        raise ValueError(f"{path}: drugs must be ordered by mechanism class, so that class sizes index the rows of C")
    expected = [index for index, size in enumerate(sizes) for _ in range(size)]
    if assignment != expected:
        raise ValueError(f"{path}: the drugs' mechanisms {assignment} do not match the class sizes {sizes}")
    for drug, mechanism in enumerate(assignment):
        if matrix[drug][mechanism] != 1.0:
            raise ValueError(f"{path}: drug {drugs[drug]} must select fully for its own mechanism {mechanisms[mechanism]}")
    return DataInstance(
        slug=slug,
        drugs=drugs,
        mechanisms=mechanisms,
        class_sizes=sizes,
        cross_resistance=matrix,
        unmeasured_mechanisms=tuple(record.get("unmeasured_mechanisms", ())),
        source=record["source"],
    )


def main(argv: list[str]) -> int:
    if not argv:
        for slug in available():
            instance = load(slug)
            print(f"{slug}: {instance.n_drugs} drugs, {instance.n_mechanisms} mechanisms, class sizes {list(instance.class_sizes)}, "
                  f"{len(instance.unmeasured_mechanisms)} unmeasured")  # fmt: skip
        return 0
    from ocmdp.envs.toy import ToyConfig, ToyOCMDPEnv

    instance = load(argv[0])
    env = ToyOCMDPEnv(ToyConfig(**instance.toy_config_kwargs()))  # the entry has to build an environment, not just parse
    print(f"{instance.slug}: {instance.source['citation']}")
    print(f"licence: {instance.source['licence']}; accessed {instance.source['access_date']}")
    print(f"builds a ToyOCMDPEnv with {env.action_space.n} drugs and {env.coupling.n_mechanisms} mechanisms")
    print(f"class sizes {list(instance.class_sizes)} over {list(instance.mechanisms)}")
    width = max(len(code) for code in instance.drugs)
    for code, row in zip(instance.drugs, instance.cross_resistance):
        print(f"{code:<{width}} " + " ".join(f"{value:5.2f}" for value in row))
    if instance.unmeasured_mechanisms:
        print(f"unmeasured mechanisms (off-block zeros are absence of measurement): {', '.join(instance.unmeasured_mechanisms)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
