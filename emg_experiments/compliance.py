"""Deterministic source checks for the formal open-code contract."""

import ast
import re


ALLOWED_MODULES = frozenset({
    "array", "bisect", "cmath", "collections", "copy", "dataclasses", "decimal", "enum", "fractions",
    "functools", "heapq", "itertools", "json", "math", "numbers", "operator", "random", "statistics", "typing",
})
FORBIDDEN_NAMES = frozenset({
    "__import__", "open", "input", "eval", "exec", "compile", "globals", "locals", "vars", "dir", "breakpoint",
    "getattr", "setattr", "delattr", "attrgetter", "methodcaller", "lru_cache", "cache", "cached_property",
    "get_type_hints", "setcontext", "getcontext", "localcontext", "__builtins__", "__loader__", "__file__",
})
EXTERNAL_MEMBERS = frozenset({
    "os", "sys", "io", "pathlib", "subprocess", "socket", "ctypes", "signal", "resource", "mmap", "threading",
    "multiprocessing", "environ", "environb", "getenv", "time", "monotonic", "perf_counter", "process_time", "sleep",
})
FORBIDDEN_MEMBERS = FORBIDDEN_NAMES | EXTERNAL_MEMBERS
FITTER = re.compile(r"\b(?:fit|train|tune|gridsearch)(?:\b|model)")
OPTIMIZER_STEP = re.compile(r"\b(?:epoch|step|batch|gradient|update)s?\b")
SWEEP_PARAMETER = re.compile(
    r"\b(?:alphas?|lambdas?|regularizations?|ridge penalties|learning rates?|hyperparams?|hyperparameters?|"
    r"window sizes?|window lengths?|grid|param grid|candidate params|trials?)\b"
)
MODEL_SELECTION = re.compile(r"\b(?:best (?:mae|mse|rmse|loss|score|model|params|weights)|validation (?:loss|score)|"
                             r"sweep|gridsearch)\b")

OPEN_CODE_POLICY = {
    "version": "single-fit-causal-v1",
    "allowed_standard_library_modules": sorted(ALLOWED_MODULES),
    "scope_checks": "no persistent writable module state, mutable defaults, dynamic execution, or environmental inputs",
    "attribute_checks": "no private attributes or named process, clock, I/O, and environment interfaces",
    "fit_checks": "reject explicit selection among independent full-data candidates",
    "fit_review_hints": "training-style names and ambiguous search signals are advisory only",
    "inference_state": "read-only JSON checkpoint, history tuple capped at 512",
    "inference_probe": "first scored sample and every 1024 scored samples; identical calls, alternate history, fresh module",
    "confirmed_violation": "mark ineligible and preserve slot, code, artifacts and cost without replacement",
    "source_review": "apply the same criteria to every generated submission before inspecting held-out performance",
}

COMPLIANCE_CONTRACT = (
    "Submit one candidate model with one fit invocation. Allow iterative updates such as epochs, batches, and numerical "
    "solver steps for that one model. Do not search independent initializations, hyperparameters, models, or combinations "
    "of independently fitted models within one submission. Allocate another allowed attempt for a different model. "
    "Prediction state is read-only. Return the same number on identical history and state regardless of earlier calls. "
    "Do not keep counters, cache histories, modify global variables, track time, or use randomness at inference. "
    "Use locally seeded randomness only during fit. Keep module-level assignments to immutable constants. "
    "Do not use dynamic execution, private attributes, introspection, or I/O. Permitted Python modules: "
    + ", ".join(sorted(ALLOWED_MODULES)) + "."
)


class CodeComplianceError(RuntimeError):
    """A confirmed source or runtime violation of the formal open-code contract."""


def _words(name):
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).replace("_", " ").lower()


def _callee(call):
    fn = call.func
    if isinstance(fn, ast.Name):
        return fn.id
    return fn.attr if isinstance(fn, ast.Attribute) else ""


def _looks_like_fit(name):
    words = _words(name)
    return bool(FITTER.search(words) and not OPTIMIZER_STEP.search(words))


def _immutable_literal(node):
    if isinstance(node, (ast.Constant, ast.Name)):
        return True
    if isinstance(node, ast.Tuple):
        return all(_immutable_literal(value) for value in node.elts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _immutable_literal(node.operand)
    if isinstance(node, ast.BinOp):
        return _immutable_literal(node.left) and _immutable_literal(node.right)
    return False


def _root_name(node):
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _check_scopes(tree, protected_names):
    for scope in (tree, *(node for node in ast.walk(tree) if isinstance(node, ast.ClassDef))):
        for entry in scope.body:
            if isinstance(entry, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Pass)):
                continue
            if isinstance(entry, ast.Expr) and isinstance(entry.value, ast.Constant) and isinstance(entry.value.value, str):
                continue
            if isinstance(entry, (ast.Assign, ast.AnnAssign)) and _immutable_literal(entry.value):
                continue
            raise CodeComplianceError(f"Module and class scopes require declarations or immutable constants (line {entry.lineno})")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise CodeComplianceError(f"Global and nonlocal writes are prohibited (line {node.lineno})")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            if any(value is not None and not _immutable_literal(value)
                   for value in (*node.args.defaults, *node.args.kw_defaults)):
                raise CodeComplianceError(f"Function defaults must be immutable literals (line {node.lineno})")
        if (isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del))
                and _root_name(node) in protected_names):
            raise CodeComplianceError(f"Persistent namespace or function state is prohibited (line {node.lineno})")


def fit_review_hints(code: str) -> tuple[str, ...]:
    """Return advisory naming signals for the pre-score human review."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ()
    hints = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
            targets = ([node.target] if isinstance(node, ast.For) else [clause.target for clause in node.generators])
            parameter = any(SWEEP_PARAMETER.search(_words(part.id))
                            for target in targets for part in ast.walk(target) if isinstance(part, ast.Name))
            if parameter and any(MODEL_SELECTION.search(_words(part.id)) for part in ast.walk(node)
                                 if isinstance(part, ast.Name)):
                hints.add(f"Review parameter-like names and selection signals near line {node.lineno}")
        if isinstance(node, ast.Call) and _looks_like_fit(_callee(node)) and _callee(node) != "fit":
            hints.add(f"Review training-style helper call at line {node.lineno}")
    return tuple(sorted(hints))


def _depends_on_candidate_setting(helper):
    args = [*helper.args.posonlyargs, *helper.args.args]
    if len(args) != 2:
        return False
    subscripts = [node for node in ast.walk(helper) if isinstance(node, ast.Subscript)]
    reads_targets = any(isinstance(item.slice, ast.Constant) and item.slice.value == "angles" for item in subscripts)
    index_nodes = {part for item in subscripts for part in ast.walk(item.slice)}
    returns = [node.value for node in ast.walk(helper) if isinstance(node, ast.Return) and node.value is not None]
    return reads_targets and any(isinstance(part, ast.BinOp) and part not in index_nodes
                                 and any(isinstance(name, ast.Name) and name.id == args[1].arg
                                         for name in ast.walk(part) if name not in index_nodes)
                                 for value in returns for part in ast.walk(value))


def _check_candidate_selection(tree):
    """Reject explicit selection among fresh whole-data calls, regardless of helper names."""
    entrypoints = {item.name: item for item in tree.body if isinstance(item, ast.FunctionDef)}
    fit = entrypoints.get("fit")
    if fit is None:
        return
    parameters = fit.args.posonlyargs or fit.args.args
    if not parameters:
        return
    recordings = parameters[0].arg

    selections = {}
    for statement in fit.body:
        if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)):
            selections[statement.targets[0].id] = statement.value
        if not isinstance(statement, ast.Return):
            continue
        for selector in ast.walk(statement):
            if (not isinstance(selector, ast.Call) or not isinstance(selector.func, ast.Name)
                    or selector.func.id not in {"min", "max"} or selector.func.id in entrypoints
                    or len(selector.args) != 1):
                continue
            source = selector.args[0]
            if isinstance(source, ast.Name):
                source = selections.get(source.id)
            if not isinstance(source, (ast.ListComp, ast.GeneratorExp)) or len(source.generators) != 1:
                continue
            candidate, choice = source.elt, source.generators[0].target
            if (isinstance(candidate, ast.Call) and isinstance(candidate.func, ast.Name)
                    and candidate.func.id in entrypoints and len(candidate.args) == 2 and not candidate.keywords
                    and all(isinstance(arg, ast.Name) for arg in candidate.args) and isinstance(choice, ast.Name)
                    and candidate.args[0].id == recordings and candidate.args[1].id == choice.id
                    and _depends_on_candidate_setting(entrypoints[candidate.func.id])):
                raise CodeComplianceError(f"Independent candidate selection from repeated full-data fits (line {source.lineno})")


def check_source(code: str) -> None:
    """Reject identifiable contract violations without evaluating generated Python."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return  # The isolated worker reports malformed code using its normal sanitized error path.
    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    imports = set()
    randomness = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for entry in node.names:
                module = entry.name if isinstance(node, ast.Import) else node.module
                alias = entry.asname or entry.name.split(".")[0]
                if (module not in ALLOWED_MODULES or getattr(node, "level", 0) or entry.name == "*"
                        or entry.name in FORBIDDEN_MEMBERS or entry.name.startswith("_")):
                    raise CodeComplianceError(f"Import outside the formal open-code allowlist (line {node.lineno})")
                imports.add(alias)
                if module == "random":
                    randomness.add(alias)
        if ((isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES)
                or (isinstance(node, ast.Attribute)
                    and (node.attr in FORBIDDEN_MEMBERS or node.attr.startswith("_")))):
            raise CodeComplianceError(f"Dynamic execution, introspection, or external state is prohibited (line {node.lineno})")
    classes = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    _check_scopes(tree, imports | set(functions) | classes)
    _check_candidate_selection(tree)
    pending = {"predict"} & functions.keys()
    visited = set()
    while pending:
        name = pending.pop()
        visited.add(name)
        names = {node.id for node in ast.walk(functions[name]) if isinstance(node, ast.Name)}
        if randomness & names:
            raise CodeComplianceError(f"Predict and its helpers must not access randomness (line {functions[name].lineno})")
        pending.update((names & functions.keys()) - visited)
