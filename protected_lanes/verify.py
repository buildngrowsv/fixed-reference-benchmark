"""Recompute the protected-lane readout from recorded evaluation endpoints."""
import json
from math import isclose
from pathlib import Path


def main():
    evidence = json.loads(Path(__file__).with_name("evidence.json").read_text())
    rev = evidence["source_revision"]
    summary = evidence["summary"]["result"]
    assert evidence["summary"]["receipt"]["revision"] == rev
    assert summary["missing"] == []
    measurements = {}
    for name, arm in evidence["arms"].items():
        receipt, report = arm["receipt"], arm["result"]
        assert (receipt["revision"], receipt["status"], receipt["exit"]) == (rev, "done", 0)
        first, last = report["curve"][0], report["curve"][-1]
        assert first["step"] == 0 and last["step"] == summary["compared_at_step"] == 4882
        assert last["tokens"] == report["tokens"] == last["step"] * 16 * 1024
        assert report["decision"] == "trained" and not report["diverged"] and not report["stopped_early"]
        gain = first["icelandic"] - last["icelandic"]
        english, python = [last[domain] - first[domain] for domain in ("english", "python")]
        assert isclose(gain, report["icelandic_gain"])
        assert isclose((english + python) / 2, report["forgetting"])
        assert isclose(english, report["english_change"]) and isclose(python, report["python_change"])
        measurements[name] = (gain, (english + python) / 2)
        print(f"{name:17} gain {gain:+.3f}   English {english:+.3f}   Python {python:+.3f}")

    lane_gain, lane_forgetting = measurements["lane"]
    assert measurements["full"][0] < 0 and measurements["replay"][0] < 0
    assert all(lane_gain > measurements[name][0] and lane_forgetting < measurements[name][1]
               for name in ("blockexp", "lora"))
    assert summary["checks"]["gain_ratio"] is None and summary["decision"] == "lane_partial"
    scale = evidence["scale"]
    assert scale["blockexp"]["receipt"]["status"] == "failed"
    assert scale["replay"]["result"]["decision"] == "diverged"
    assert scale["lane"]["result"]["tokens"] == 49_987_584
    print("Verified the 0.5B comparison and incomplete original 1.5B comparison.")


if __name__ == "__main__":
    main()
