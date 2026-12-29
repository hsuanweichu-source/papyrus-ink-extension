"""Check the public aggregate files. Standard library only. No model required."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent/"results"


def rows(name, **filters):
    with (ROOT/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
        result = [r for r in csv.DictReader(f)
                  if all(r[k] == str(v) for k, v in filters.items())]
    if not result:
        raise ValueError((name, filters))
    return result


def total(records, *keys):
    return tuple(sum(int(r[k]) for r in records) for k in keys)


def check(observed, expected):
    if observed != expected:
        raise ValueError(f"found {observed}, expected {expected}")


def parts(records, label="region"):
    check(sorted(r[label] for r in records), ["F1", "F2", "F3"])
    return sorted(records, key=lambda r: r[label])


def run():
    for model, expected in [("nine", (4194, 5599, 5819, 5814, 5800, 5783, 8758, 8055)),
                            ("one", (3801, 4819, 4752, 4732, 4727, 4764, 7728, 7258))]:
        a = []
        for method, area in [("old", 674610), ("grid", 72608), ("flex", 126642), ("neutral", 162937)]:
            x = parts(rows("boundary", model=model, method=method, arm="equal"))
            check(total(x, "area", "calls"), (area, 14523))
            a.append(total(x, "hits")[0])
        for mode, n, size in [("border", 31, 164068), ("prefix", 26, 158770)]:
            x = parts(rows("stops", model=model, mode=mode, arm="equal"))
            check(total(x, "windows", "area", "calls", "old_next"), (n, size, 14523, a[0]))
            a.append(total(x, "hits")[0])
            if mode == "border":
                for r in x:
                    if int(r["hits"]) <= int(r["old_next"]):
                        raise ValueError("check per-region continuation comparison")
                check(total(x, "area_hits"), (17281,))
                check(843264 + size, 1007332)
        full = parts(rows("matched_review", model=model, arm="A"), "sheet")
        check(total(full, "n"), (28205,))
        a.extend(total(full, "new", "prior"))
        check(tuple(a), expected)
        print(model, "equal review counts (next, grid, flexible, masked, coverage, 95%)", *a[:6])
        print("  full plan minus next at 28,205 selections", a[6]-a[7])
    p = parts(rows("parts", model="nine", first="neutral", last="flex", arm="equal", where="first_only"))
    check(total(p, "area", "area_hits", "calls_first", "hits_first"), (36295, 707, 458, 98))
    c = parts(rows("parts", model="nine", first="neutral", last="flex", arm="equal", where="common"))
    check(total(c, "hits_first", "hits_last"), (5716, 5819))
    check(5716+98, 5814)
    p = parts(rows("reduced", model="nine", pct=95, mode="all"))
    check(total(p, "keep", "area", "calls", "hits", "full_matched_hits"), (48, 134348, 26871, 8432, 8542))
    for method, hit, lost in [("keep", 84333, 0), ("pooled", 84816, 1102),
                               ("prior", 95304, 44240), ("deployed", 96744, 49305)]:
        x = parts(rows("historical", model="nine", method=method))
        check(total(x, "area", "candidates", "hits", "lost_prior"), (984286, 196859, hit, lost))
    x = rows("context", mode="border")
    check(total(x, "area", "labels", "calls", "hits"), (164068, 17281, 14523, 5800))
    donor = parts(rows("donor", method="deployed", quota="fifth"))
    check(total(donor, "calls", "hits", "full_hits", "gained", "lost"), (28205, 10203, 8758, 2145, 700))
    for r in donor:
        check(int(r["gained"])-int(r["lost"]), int(r["hits"])-int(r["full_hits"]))
    changes_by_fill = parts(rows("mirror_change", model="nine", plan="matched"))
    check(total(changes_by_fill, "different_scores", "changed_equal_calls"), (43092, 0))
    changes = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            def count(name):
                return total(parts(rows("offset", method=name, model="nine",
                                        arm="equal", dy=dy, dx=dx)), "hits")[0]
            changes.append(count("neutral")-count("flex"))
    check((min(changes), max(changes)), (-7, -2))
    for method in ("matched", "dense", "mirror64", "mirror32"):
        q = parts(rows("sensitivity", method=method, arm="equal", model="nine"))
        check(total(q, "windows", "calls"), (34, 14523))
        print("  alternative context", method, *total(q, "area", "hits"))
    print("All extension comparisons consistent. The checks use aggregate files only.")


if __name__ == "__main__":
    run()
