"""The analysis must be able to say both yes and no: planted streams where changing depth pays, and where it does not."""
import numpy as np
import analyze as A

if __name__ == "__main__":
    rng = np.random.default_rng(3)
    flat, steep = np.full(10, 3000.0), np.linspace(20000, 1000, 10)

    def verdicts(curves):
        rows = []
        for k in range(8):
            clean = np.concatenate([np.repeat(c[:, None], 4096 // len(curves), 1) for c in curves], 1)
            rows.append({"source": str(k), "start": 0, "bits_e4": np.maximum(0, 10 * clean + rng.normal(0, 3000, clean.shape)).round().tolist()})
        return {h: v["verdict"] for h, v in A.main({"rows": rows})["verdicts"].items()}

    usual = A.CURVE
    print("as calibrated:", a := verdicts([usual]))
    print("much steeper than calibrated:", b := verdicts([steep]))
    assert a == {"H1": "supported", "H2": "supported", "H3": "supported"}
    assert b["H2"] == "contradicted" and b["H3"] == "contradicted"
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location("q2", pathlib.Path(__file__).parents[1] / "q2-two-ahead/analyze.py")
    q2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(q2)
    for _ in range(200):
        bits, cost = rng.integers(0, 9000, (100, 10)).tolist(), np.sort(rng.integers(0, 5000, 10)).tolist()
        assert A.levels(bits, cost, 2, 64, 100, 2000) == q2.levels(bits, cost, 2, 64, 100, 2000)
    print("ok")
