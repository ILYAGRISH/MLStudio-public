import importlib.util
import unittest

from backend import explainability_exercises, exercises


class ExplainabilityExercises(unittest.TestCase):
    def test_report_based_grades(self):
        for task, answer in zip(explainability_exercises.EXERCISES, (23, 2410, 18, 3)):
            key = task["id"]
            report = explainability_exercises.report(key)
            self.assertTrue(exercises.grade(key, [report], str(answer))[0])
            self.assertFalse(exercises.grade(key, [report], str(answer + 1))[0])


@unittest.skipUnless(importlib.util.find_spec("shap"), "requires the ML environment")
class ExplainabilityExperiments(unittest.TestCase):
    def test_signed_tree_attributions_and_ice_use_same_predictions(self):
        from backend.explainability import ice, tabular

        report = tabular()
        self.assertEqual(len(report["examples"]), 111)
        for row in report["examples"]:
            self.assertAlmostEqual(row["base"] + sum(row["shap"]), row["prediction"], places=9)
        for feature in (0, 2):
            curve = ice(feature, 1)
            self.assertEqual(len(curve["grid"]), len(curve["individual"]))
            self.assertEqual(curve["grid"], sorted(set(curve["grid"])))
            self.assertAlmostEqual(curve["observed"]["y"], report["examples"][0]["prediction"])

    def test_one_seed_preserves_perturbations_but_changes_local_weights(self):
        from backend.explainability import perturbation

        narrow = perturbation(.6, .2, .2, 42)
        wide = perturbation(.6, .2, .9, 42)
        self.assertEqual(narrow["point"]["p"], wide["point"]["p"])
        for first, second in zip(narrow["samples"], wide["samples"], strict=True):
            self.assertEqual((first["x"], first["y"], first["p"]), (second["x"], second["y"], second["p"]))
            self.assertLessEqual(first["weight"], second["weight"])
        self.assertNotEqual(narrow["coefficients"], wide["coefficients"])
