"""Offline release and pipeline regression tests. No API calls or model downloads."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import run_benchmark as runner
import bench_data_loader as loader
import eval_ctf_patterns as patterns
import run_ctf_evaluation as ctf
import step_judge_baseline as judge


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "input.jsonl"
        self.rows = [dict(source_index=i, user_id="same", dataset="TripAdvisor",
                          profiling_model="test", profile=f"Profile {i}",
                          interaction_history_text="[1] Hotel: A\ncontinued\n[2] Hotel: B",
                          binary_label="unfaithful" if i else "faithful",
                          graded_level="mostly_faithful" if i else "fully_faithful",
                          P1=0, P2=0, P3=0, P4=int(bool(i)), P5=0) for i in (0, 17)]
        self.path.write_text("".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8")
        quiet = redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def test_loader(self):
        rows = runner.load_items(gt_file=self.path)
        self.assertEqual([r["gt_label"] for r in rows], [1, 0])
        self.assertEqual([r["gt_label"] for r in runner.load_items(True, gt_file=self.path)], [1, 1])
        self.assertEqual(len(runner.load_items(max_items=1, gt_file=self.path)), 1)
        with self.assertRaises(ValueError):
            loader.load_benchmark_data(gt_file=self.path, datasets=["unknown"])
        with self.path.open("a") as f:
            print(json.dumps(self.rows[0]), file=f)
        with self.assertRaises(ValueError):
            runner.load_items(gt_file=self.path)

    def test_prediction_roundtrip(self):
        args = ["run_benchmark.py", "--gt_file", str(self.path), "--output_dir", str(self.root)]
        with patch.object(sys, "argv", args + ["--method", "random"]):
            runner.main()
        saved = self.root / "benchmark_results.json"
        metrics = json.loads(saved.read_text())["Random"]
        preds = self.root / "random_preds.json"
        self.assertEqual(metrics["Overall"]["n"], 2)
        rows = json.loads(preds.read_text())
        preds.write_text(json.dumps(rows[::-1]))
        with patch.object(sys, "argv", args + ["--method", "eval", "--eval_predictions", str(preds)]):
            runner.main()
            self.assertEqual(json.loads(saved.read_text())["random_preds"], metrics)
            preds.write_text(json.dumps(rows * 2))
            with self.assertRaises(ValueError):
                runner.main()

    def test_ctf_pairing(self):
        cf = self.root / "cf.jsonl"
        cf.write_text("".join(json.dumps(dict(source_index=i, profile="Reversed")) + "\n"
                              for i in (17, 0)), encoding="utf-8")
        pair = {"temporal_claims": ["A then B"]}
        grounded = {"grounded_claims": [{"claim": "A then B", "is_grounded": True}],
                    "summary": {"grounding_rate": 1}}
        with patch.multiple(ctf.step1, URL="mock", TOKEN="fake"), \
             patch.object(ctf.step1, "call_llm_api", return_value=json.dumps(
                 dict(original=pair, counterfactual=pair))), \
             patch.object(ctf.step2, "call_llm", return_value=json.dumps(grounded)) as ground, \
             patch.object(ctf.step3, "call_llm", return_value='{"alignment_score": 1}'):
            ctf.run_ctf_pipeline(str(self.path), str(cf), str(self.path), str(self.root))
            self.assertIn("[1] Hotel: B\n[2] Hotel: A\ncontinued", ground.call_args_list[1].args[0])
            ctf.run_ctf_pipeline(str(self.path), str(cf), str(self.path), str(self.root),
                                 start_from_step=2, resume=True)
            self.assertEqual(ground.call_count, 6)
        result = self.root / "step3_ctf_scores.json"
        scores = json.loads(result.read_text(encoding="utf-8"))
        self.assertEqual([r["source_index"] for r in scores], [0, 17])
        self.assertTrue(patterns.load_gt_from_ctf_results(scores)[17]["P4"])
        with patch.object(sys, "argv", ["eval", "--gt_from_ctf", "--ctf_results", str(result),
                                        "--ablation", "hybrid_p4valid"]):
            patterns.main()

    def test_stepjudge_resume(self):
        rows = runner.load_items(gt_file=self.path)
        out = self.root / "preds.json"
        with patch.object(judge, "require_api"), patch.object(judge, "call_llm_api",
                return_value='[{"claim":"A","verdict":"supported"}]'):
            judge.run_step_judge(rows[:1], "test", 1, output_path=out)
            previous = json.loads(out.read_text(encoding="utf-8"))["results"]
            judge.run_step_judge(rows[1:], "test", 1, output_path=out, previous=previous)
        self.assertEqual([r["source_index"] for r in json.loads(out.read_text())["results"]], [0, 17])

    @unittest.skipUnless(loader.GT_FILE.exists() and (loader.DATA_DIR / "evidence.jsonl").exists(), "Download release JSONL files first")
    def test_local_release(self):
        loader.check_release()
        rows = runner.load_items()
        self.assertEqual(len(rows), 1021)
        self.assertEqual(sum(r["gt_label"] for r in rows), 30)
        self.assertEqual(len({r["source_index"] for r in rows}), 1021)
        self.assertEqual(len(loader.load_benchmark_data(total_samples=200, pattern_balanced=True,
                                                      datasets=["TripAdvisor", "Yelp2019"])), 200)


if __name__ == "__main__":
    unittest.main()
