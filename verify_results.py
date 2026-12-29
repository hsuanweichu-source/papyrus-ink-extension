"""Verify the aggregate study record using the Python standard library."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent


def check(data, model, detector):
    rows = [r for r in data if r["detector"] == model]
    if len(rows) != 3 or {r["region"] for r in rows} != {"F1", "F2", "F3"}:
        raise ValueError("missing or repeated fragment")
    def total(key, method=None):
        parts = [r[key] if method is None else r[method][key] for r in rows]
        return [sum(pair[i] for pair in parts) for i in (0, 1)]
    def same(a, b):
        if a != b:
            raise ValueError((a, b))
    same(total("eligible"), [1007332, 186639])
    same(total("original"), [843264, 169358])
    same(total("area", "full"), [141022, 16975])
    same(total("area", "flex"), [126642, 16574])
    same(total("area", "grid"), [72608, 13476])
    same([sum(r[m]["extra_windows"] for r in rows) for m in ["full", "grid", "flex"]], [370, 34, 34])
    same([total("baseline"), total("selected", "full"), total("p05", "full"),
          total("old_next_p05"), total("equal", "flex"), total("equal", "grid")], detector)
    for r in rows:
        same(r["grid"]["equal"][0], r["flex"]["equal"][0])
        same(r["grid"]["extra_windows"], r["flex"]["extra_windows"])
        same(r["old_next_p05"][0], r["full"]["p05"][0])
        if r["flex"]["area"][0] <= r["grid"]["area"][0]:
            raise ValueError("unexpected matched area")
    n0, hit0 = total("baseline")
    print(model)
    for tag in ["original", "selected", "p05"]:
        n, h = [0, 0] if tag == "original" else total(tag, "full")
        print(f"  {tag:9}   TP {h+hit0:6}   FP {n+n0-h-hit0:6}   "
              f"precision {100*(h+hit0)/(n+n0):.2f}%   recall {100*(h+hit0)/186639:.2f}%")
    deltas = [r["flex"]["equal"][1] - r["grid"]["equal"][1] for r in sorted(rows, key=lambda r: r["region"])]
    print("  Equal-window and equal-count differences by fragment", deltas)


if __name__ == "__main__":
    data = json.loads((ROOT / "results/study_results.json").read_text(encoding="utf-8"))
    if len(data) != 6:
        raise ValueError("expected six summaries")
    check(data, "one", [[168654, 64207], [28205, 7728], [7014, 2644],
                        [7014, 1788], [14523, 4752], [14523, 4819]])
    check(data, "nine", [[168654, 75575], [28205, 8758], [4621, 2333],
                         [4621, 1200], [14523, 5819], [14523, 5599]])
    print("Aggregate record verified. This check does not access CT, labels, or weights.")
