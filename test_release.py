"""Offline release and pipeline regression tests. No API calls or model downloads."""
import io
import os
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
import generate_counterfactual_profiles as cf_gen


cf_reversed = cf_gen.reversed_history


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
        with patch.object(ctf.step1, "require_api"), \
             patch.object(ctf.step1, "call_llm_api", return_value=json.dumps(
                 dict(original=pair, counterfactual=pair))), \
             patch.object(ctf.step2, "call_llm", return_value=json.dumps(grounded)) as ground, \
             patch.object(ctf.step3, "call_llm", return_value='{"alignment_score": 1}'):
            ctf.run_ctf_pipeline(str(self.path), str(cf), str(self.path), str(self.root))
            self.assertIn("[1] Hotel: B\n[2] Hotel: A\ncontinued", ground.call_args_list[1].args[0])
            ctf.run_ctf_pipeline(str(self.path), str(cf), str(self.path), str(self.root),
                                 start_from_step=2, resume=True)
            self.assertEqual(ground.call_count, 4)   # one grounding call per condition
        result = self.root / "step3_ctf_scores.json"
        scores = json.loads(result.read_text(encoding="utf-8"))
        self.assertEqual([r["source_index"] for r in scores], [0, 17])
        for path in self.root.glob("step*.json"):
            for row in json.loads(path.read_text(encoding="utf-8")):
                self.assertFalse(set(row) & {"active_patterns", "binary_label", "P4", "P5", "gt_label"})
        labels = self.root / "labels.csv"
        labels.write_text("source_index,P4,P5\n0,0,0\n17,1,0\n", encoding="utf-8")
        self.assertEqual(patterns.load_gt_patterns(labels, {0, 17})[17], {"P4": True, "P5": False})
        with patch.object(sys, "argv", ["eval", "--labels", str(labels), "--ctf_results", str(result)]):
            patterns.main()

    def test_ctf_label_independence(self):
        row = dict(source_index=17, ctf_scores={"S_sens": 0.8},
                   original={"p4_rate": 0.05, "p5_rate": 0.6},
                   counterfactual={"p4_rate": 1, "p5_rate": 0})
        before = patterns.ctf_to_pattern_predictions([row])
        self.assertEqual(before[17], {"P4": False, "P5": True})
        row.update(active_patterns=["P4"], P4=1, P5=0, gt_label=0)
        self.assertEqual(before, patterns.ctf_to_pattern_predictions([row]))
        self.assertEqual(loader.inference_fields(self.rows[1]),
                         loader.inference_fields(dict(self.rows[1], binary_label="faithful", P4=0)))
        with self.assertRaises(ValueError):
            patterns.load_gt_patterns(self.path, {99})

    def test_ctf_reference_order(self):
        result = self.root / "scores.json"
        result.write_text(json.dumps([dict(source_index=17, active_patterns=["P5"],
                                          ctf_scores={"S_sens": 1.0},
                                          original={"p4_rate": 1, "p5_rate": 0})]), encoding="utf8")
        calls = []
        predict = patterns.ctf_to_pattern_predictions
        def record_prediction(rows, ablation):
            decisions = predict(rows, ablation)
            calls.append(decisions)
            return decisions

        def read_reference(path, keys):
            self.assertEqual(calls, [{17: {"P4": True, "P5": False}}])
            return {17: {"P4": False, "P5": True}}

        with patch.object(sys, "argv", ["eval", "--ctf_results", str(result)]), \
             patch.object(patterns, "ctf_to_pattern_predictions", side_effect=record_prediction), \
             patch.object(patterns, "load_gt_patterns", side_effect=read_reference) as labels:
            patterns.main()
            labels.assert_called_once()
        self.assertEqual(len(calls), 1)

    def test_ctf_no_tuning_flags(self):
        from contextlib import redirect_stderr
        for option in ("--sweep", "--gt_from_ctf", "--gated_threshold_p4", "--gated_beta_p5"):
            with patch.object(sys, "argv", ["eval", "--ctf_results", "unused", option]), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    patterns.main()
                self.assertEqual(error.exception.code, 2)

    def test_stepjudge_resume(self):
        rows = runner.load_items(gt_file=self.path)
        out = self.root / "preds.json"
        with patch.object(judge, "require_api"), patch.object(judge, "call_llm_api",
                return_value='[{"claim":"A","verdict":"supported"}]'):
            judge.run_step_judge(rows[:1], "test", 1, output_path=out)
            previous = json.loads(out.read_text(encoding="utf-8"))["results"]
            judge.run_step_judge(rows[1:], "test", 1, output_path=out, previous=previous)
        self.assertEqual([r["source_index"] for r in json.loads(out.read_text())["results"]], [0, 17])

    def test_openrouter_client(self):
        import openrouter_client as client
        with patch.object(client, "OPENROUTER_API_KEY", client.PLACEHOLDER_KEY):
            with self.assertRaises(ValueError):
                client.chat("hello")
        captured = {}

        class Reply:
            def __enter__(self):
                return io.StringIO(json.dumps({"choices": [{"message": {"content": " unfaithful "}}]}))

            def __exit__(self, *exc):
                return False

        def fake_urlopen(request, timeout):
            captured["url"] = request.full_url
            captured["auth"] = request.get_header("Authorization")
            captured["body"] = json.loads(request.data)
            return Reply()

        with patch.object(client, "OPENROUTER_API_KEY", "test-key"), patch.object(client.urllib.request, "urlopen", fake_urlopen):
            self.assertEqual(client.chat("Is it faithful?", system_prompt="Judge."), "unfaithful")
        self.assertEqual(captured["url"], os.getenv("OPENROUTER_API_URL", "https://openrouter.ai/api/v1/chat/completions"))
        self.assertEqual(captured["auth"], "Bearer test-key")
        self.assertEqual(captured["body"]["model"], "openai/gpt-4o")
        self.assertEqual([m["role"] for m in captured["body"]["messages"]], ["system", "user"])

    def test_judge_model_override(self):
        import llm_as_a_judge as standalone
        response = json.dumps({f"P{i}_example": {"score": 5} for i in range(1, 6)})
        args = ["judge", "--model", "test/override", "--output_dir", str(self.root)]
        with patch.object(sys, "argv", args), patch.object(standalone, "require_api"), \
             patch.object(standalone, "MODEL", standalone.DEFAULT_MODEL), \
             patch.object(loader, "load_benchmark_data", return_value=runner.load_items(gt_file=self.path)), \
             patch.object(standalone, "chat", return_value=response) as chat:
            standalone.main()
        self.assertEqual([c.kwargs["model"] for c in chat.call_args_list], ["test/override"] * 2)

    def test_temporal_judge_custom_labels(self):
        import temporal_judges as judges
        predictions = self.root / "step.json"
        predictions.write_text(json.dumps({"results": [
            {"source_index": 0, "P4": False, "P5": False},
            {"source_index": 17, "P4": True, "P5": True}]}), encoding="utf-8")
        args = ["judges", "--evaluate", str(predictions), "--gt_file", str(self.path)]
        with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()) as output:
            judges.main()
        self.assertIn("step.json", output.getvalue())
        self.assertIn("judged 1.000", " ".join(output.getvalue().split()))

    def test_fixed_ctf_boundaries(self):
        def classify(sens, p4, p5):
            row = dict(source_index=1, ctf_scores={"S_sens": sens},
                       original={"p4_rate": p4, "p5_rate": p5},
                       counterfactual={"p4_rate": 1, "p5_rate": 1})
            return patterns.ctf_to_pattern_predictions([row])[1]

        self.assertEqual(classify(0.65, 0.05, 0.15), {"P4": False, "P5": False})
        self.assertEqual(classify(1.0, 0.051, 0.151), {"P4": True, "P5": True})
        self.assertEqual(classify(0.649, 0, 0), {"P4": True, "P5": False})
        self.assertEqual(classify(0.30, 0, 0), {"P4": True, "P5": False})
        self.assertEqual(classify(0.299, 0, 0), {"P4": True, "P5": True})

    def test_gated_rule(self):
        base = {"ctf_scores": {"S_sens": 0.8, "abstain": False}, "original": {"p4_rate": 0.0, "p5_rate": 0.6},
                "counterfactual": {"p4_rate": 0.0, "p5_rate": 0.8}}
        sensitive = dict(base, source_index=0)
        insensitive = json.loads(json.dumps(base))
        insensitive["source_index"] = 1
        insensitive["ctf_scores"]["S_sens"] = 0.1          # 1 - S_sens = 0.9 > 0.70
        abstained = {"source_index": 2, "ctf_scores": {"abstain": True}}
        preds = patterns.ctf_to_pattern_predictions([sensitive, insensitive, abstained])
        # sensitive profile: the counterfactual P5 rate is ignored, the original one (0.6 > 0.15) counts
        self.assertEqual(preds[0], {"P4": False, "P5": True})
        self.assertEqual(preds[1], {"P4": False, "P5": True})
        self.assertEqual(preds[2], {"P4": False, "P5": False})
        only_cf = json.loads(json.dumps(base))
        only_cf["source_index"] = 3
        only_cf["original"]["p5_rate"] = 0.0
        self.assertEqual(patterns.ctf_to_pattern_predictions([only_cf])[3]["P5"], False)
        only_cf_insensitive = json.loads(json.dumps(only_cf))
        only_cf_insensitive["source_index"] = 4
        only_cf_insensitive["ctf_scores"]["S_sens"] = 0.0
        self.assertEqual(patterns.ctf_to_pattern_predictions([only_cf_insensitive])[4]["P5"], True)
        insensitive["ctf_scores"].update(S_valid=1.0, p5_score=0.8)
        legacy = patterns.ctf_to_pattern_predictions([insensitive], ablation="hybrid_p4valid")
        self.assertEqual(legacy[1], {"P4": False, "P5": True})

    def test_grounding_and_judges(self):
        import temporal_judges as judges
        history = "\n".join(f"[{i}] Hotel: H{i} | Rating: 4/5" for i in range(1, 71))
        prompt = ctf.step2.build_grounding_prompt(["Over time, the user shifted to H1."], history)
        self.assertIn("entries [1] to [23]", prompt)
        self.assertLess(prompt.index('"label"'), prompt.index('"reason"'))
        answer = json.dumps({"grounded_claims": [{"claim_id": 1, "claim": "Over time, the user shifted to H1.",
                                                 "claim_type": "shift", "label": "P5", "reason": "early"}],
                            "summary": {"total_claims": 1}})
        grounded = ctf.step2.parse_grounding(answer, ["Over time, the user shifted to H1."])
        self.assertTrue(grounded["grounded_claims"][0]["p5_verdict"])
        self.assertEqual(grounded["summary"]["grounding_rate"], 0.0)
        row = {"profile": "Initially X. Later Y.", "history": history}
        with patch.object(judges, "chat", return_value='Thinking...\nFinal answer: {"P4": true, "P5": false}'):
            self.assertEqual(judges.judge("cot", row, "m"), {"P4": True, "P5": False})
        with patch.object(judges, "chat", return_value='{"P4": false, "P5": true}'):
            self.assertEqual(judges.judge("direct", row, "m"), {"P4": False, "P5": True})
        with patch.object(ctf.step2, "call_llm", return_value=answer) as ground:
            result = ctf.step2.ground_claims(["Over time, the user shifted to H1."], history)
        self.assertEqual(ground.call_count, 1)
        self.assertFalse(result["grounded_claims"][0]["is_grounded"])
        reversed_text = cf_reversed("[1] Hotel: A | Rating: 5\ncontinued\n[2] Hotel: B | Rating: 4")
        self.assertTrue(reversed_text.startswith("[1] Hotel: B"), reversed_text)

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
