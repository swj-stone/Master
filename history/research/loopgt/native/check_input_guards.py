"""Exercise input guards in a staged checkout without changing its pinned table."""
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from loopgt.core.certificates import verify_file


def rejection(function, argument, expected):
    try:
        function(argument)
    except ValueError as error:
        if str(error) == expected:
            return str(error)
        raise AssertionError(f"Expected {expected!r}, got {str(error)!r}") from error
    raise AssertionError(f"Expected rejection: {expected}")


def change_one_cell(rows, field, new_value):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerow(dict(rows[0], **{field: new_value}))
    writer.writerows(rows[1:])
    return output.getvalue().encode("utf-8")


def main():
    root = Path.cwd()
    domain = root / "domains/single_peer"
    checker_file = domain / "checkers.py"
    spec = importlib.util.spec_from_file_location("staged_checker", checker_file)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    original = root / "notes/sources/benchmark.csv"
    source = original.read_bytes()
    rows = checker.read_pinned_table(original)
    if len(rows) != 405:
        raise AssertionError("Unexpected number of configurations.")
    pin_error = "The input table differs from the pinned artifact."
    cases = (
        ("digest", source + b"\n", None),
        ("duplicate_id", change_one_cell(rows, "case_id", rows[1]["case_id"]),
         "Duplicated configuration id."),
        ("matched_width", change_one_cell(rows, "k_random_fast", str(int(rows[0]["k_fast"]) + 1)),
         "The compared widths differ."),
    )
    results = {}
    with TemporaryDirectory() as temp:
        for name, content, semantic_error in cases:
            path = Path(temp) / f"{name}.csv"
            path.write_bytes(content)
            rejected_by_pin = rejection(checker.read_pinned_table, path, pin_error)
            if semantic_error is None:
                if checker.parse_table(path.read_bytes()) != rows:
                    raise AssertionError("Blank-line mutation unexpectedly changed the data.")
                semantic_result = "Unchanged parsed rows."
            else:
                semantic_result = rejection(checker.parse_table, path.read_bytes(), semantic_error)
            results[name] = {"pinned_reader": rejected_by_pin, "table_parser": semantic_result}

        valid = json.loads((domain / "fixtures/valid/paper_counts.json").read_text("utf-8"))
        valid["data"]["joint_sampled"] = 215.0
        invalid = Path(temp) / "float_literal.json"
        invalid.write_text(json.dumps(valid), encoding="utf-8")
        verdict = verify_file(root, invalid)
        if verdict.valid or verdict.certificate_type or "floating-point literal 215.0" not in verdict.reason:
            raise AssertionError("Expected rejection by the upstream JSON parser.")

    if source != original.read_bytes():
        raise AssertionError("The staged source table changed.")
    print(json.dumps({
        "checker_sha256": hashlib.sha256(checker_file.read_bytes()).hexdigest(),
        "pinned_table_canonical_sha256": checker.TABLE_SHA256,
        "valid_source_rows": len(rows),
        "input_faults": results,
        "upstream_float_literal": verdict.reason,
    }, indent=2))


if __name__ == "__main__":
    main()
