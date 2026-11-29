"""The val launcher's code rule: what a val training job executes is step 1's code, so step 1's L* carries over to the val commit.

    python tools/val_code_rule.py STEP1_COMMIT REVISION

A val job runs `python experiments/train_agent.py` with PYTHONPATH at the repository root,
so Python looks for its modules in experiments/, the script's directory, then at the root,
then in the standard library and the installed packages. The rule refuses, one line per
reason on standard error and exit status 2, unless
  - the training library (LIBRARY) is the same at REVISION as at STEP1_COMMIT, and
  - every repository file that experiments/train_agent.py imports at REVISION, directly or
    through other repository modules, is the same as at STEP1_COMMIT (a file added since
    differs). train_agent.py itself is exempt: tools/launch_val_selection.sh names the tests
    that cover its changes since step 1.
Every other file under experiments/ may differ, since no val job imports it.

The import closure is computed when the rule runs, from REVISION's committed files: every
import statement of a module, wherever it stands (inside functions and try blocks too), is
resolved as Python's path finder resolves it on that search path (in each directory a
regular package, then a module, then a namespace portion; the first directory holding a
package or module wins). A name no repository file provides is the standard library's or
an installed package's. A repository file named like a built-in module is counted although
Python loads the built-in, which errs toward refusing. Imports by a name computed at run
time (importlib.import_module of a variable) are not followed. On success it prints the
repository modules the closure holds.
"""

import ast
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
ENTRY = "experiments/train_agent.py"  # the script every val job runs, exempt from the rule
SEARCH = ("experiments", "")  # a val job's module search path before the standard library: the script's directory, then the root
LIBRARY = ("ocmdp", "pyproject.toml", "seeds.yaml")  # the training library every run imports or reads besides experiments/


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout


def _join(directory: str, name: str) -> str:
    return f"{directory}/{name}" if directory else name


class _Tree:
    """The committed files of one revision, laid out as the import system would see them on disk."""

    def __init__(self, root: Path, revision: str):
        self.root, self.revision = root, revision
        self.files = set(_git(root, "ls-tree", "-r", "--name-only", "-z", revision).decode().split("\0")) - {""}
        self.dirs = {str(parent) for name in self.files for parent in PurePosixPath(name).parents} - {"."}
        self._found: dict[str, list[tuple[str, str | None, list[str] | None]]] = {}

    def source(self, path: str) -> bytes:
        return _git(self.root, "cat-file", "blob", f"{self.revision}:{path}")

    def find(self, name: str, locations: list[str]) -> tuple[str | None, list[str] | None] | None:
        """(file, submodule locations) of one name part in `locations`, as the path finder resolves it; None if no repository file provides it."""
        portions = []
        for location in locations:
            base = _join(location, name)
            if f"{base}/__init__.py" in self.files:
                return f"{base}/__init__.py", [base]
            if f"{base}.py" in self.files:
                return f"{base}.py", None
            if base in self.dirs:
                portions.append(base)
        return (None, portions) if portions else None

    def modules(self, dotted: str) -> list[tuple[str, str | None, list[str] | None]]:
        """(name, file, submodule locations) of `dotted` and of each package above it, top first, as far as repository files provide them."""
        if dotted not in self._found:
            found, locations = [], list(SEARCH)
            for part in dotted.split("."):
                spec = self.find(part, locations) if locations is not None else None  # a plain module has no submodules
                if spec is None:
                    break
                name = f"{found[-1][0]}.{part}" if found else part
                found.append((name, *spec))
                locations = spec[1]
            self._found[dotted] = found
        return self._found[dotted]


def _imported(tree: _Tree, path: str, name: str, package: bool) -> list[tuple[str, str | None, list[str] | None]]:
    """Every repository module that one module's import statements load, the packages above each included."""
    try:
        module = ast.parse(tree.source(path), filename=path)
    except SyntaxError as exc:
        raise ValueError(f"{path} at {tree.revision} does not parse: {exc}") from exc
    loaded = []
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            for alias in node.names:
                loaded += tree.modules(alias.name)
        elif isinstance(node, ast.ImportFrom):
            target = node.module or ""
            if node.level:  # relative to the module's package, as importlib resolves it; the script itself has none
                anchor = name if package else name.rpartition(".")[0]
                if not anchor or anchor.count(".") < node.level - 1:
                    continue  # Python raises ImportError here, so nothing is loaded
                anchor = anchor.rsplit(".", node.level - 1)[0]
                target = f"{anchor}.{target}" if target else anchor
            chain = tree.modules(target)
            loaded += chain
            if chain and chain[-1][0] == target and chain[-1][2] is not None:  # `from package import name` loads a submodule of that name
                for alias in node.names:
                    spec = tree.find(alias.name, chain[-1][2]) if alias.name != "*" else None
                    if spec is not None:
                        loaded.append((f"{target}.{alias.name}", *spec))
    return loaded


def import_closure(revision: str, root: Path = ROOT) -> dict[str, str | None]:
    """Repository file -> the file whose import first reached it (None for ENTRY), for every file a val job imports at `revision`."""
    tree = _Tree(root, revision)
    if ENTRY not in tree.files:
        raise ValueError(f"{ENTRY} is not committed at {revision}")
    reached: dict[str, str | None] = {ENTRY: None}
    queue = [(ENTRY, "__main__", False)]
    while queue:
        path, name, package = queue.pop(0)
        for module, file, locations in _imported(tree, path, name, package):
            if file is not None and file not in reached:
                reached[file] = path
                queue.append((file, module, locations is not None))
    return reached


def _chain(closure: dict[str, str | None], path: str) -> list[str]:
    chain = [path]
    while closure[chain[-1]] is not None:
        chain.append(closure[chain[-1]])
    return chain[::-1]


def refusals(step1: str, revision: str, root: Path = ROOT) -> tuple[list[str], dict[str, str | None]]:
    """The rule's refusal lines (none if it passes) and the import closure it judged."""
    closure = import_closure(revision, root)
    changed = set(_git(root, "diff", "--no-renames", "--name-only", "-z", step1, revision, "--").decode().split("\0")) - {""}
    lines = []
    if any(path == entry or path.startswith(f"{entry}/") for path in changed for entry in LIBRARY):
        lines.append(f"refused: the training library ({' '.join(LIBRARY)}) differs from step 1's commit {step1}")
    for path in sorted((changed & set(closure)) - {ENTRY}):
        lines.append(f"refused: {path} differs from step 1's commit {step1}, and a val job imports it ({' -> '.join(_chain(closure, path))}); "
                     f"of the files a val job imports, only {ENTRY} may differ")  # fmt: skip
    return lines, closure


def main() -> int:
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} STEP1_COMMIT REVISION", file=sys.stderr)
        return 64
    step1, revision = sys.argv[1:]
    try:
        lines, closure = refusals(step1, revision)
    except subprocess.CalledProcessError as exc:
        print(f"refused: git {' '.join(exc.cmd[1:])} failed: {exc.stderr.decode(errors='replace').strip()}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    if lines:
        print("\n".join(lines), file=sys.stderr)
        return 2
    library = [path for path in closure if path.split("/")[0] in LIBRARY]
    named = sorted(path for path in closure if path != ENTRY and path not in library)
    print(f"code rule: the training library and the {len(closure) - 1} repository module(s) {ENTRY} imports at {revision} equal step 1's "
          f"commit {step1}: {', '.join(named) or 'none outside the library'}, and {len(library)} under the library")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
