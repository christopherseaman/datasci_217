"""Run with uv run --project 11/assignment python3 11/scripts/test_project_utils.py."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
LECTURE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LECTURE / "assignment"))
import project_utils as utils  # noqa: E402


class ProjectHelpers(unittest.TestCase):
    def setUp(self):
        scratch = LECTURE.parent / "scratch"
        scratch.mkdir(exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_metrics_table_keeps_both_forecasts_and_split_order(self):
        may = self.root / "may.csv"
        june = self.root / "june.csv"
        may.write_text("model,n, MAE,mae ,rmse,r2\nRule,8,1.5,1.50,2,0.3\nFit,8,1,1,1.2,0.7\n")
        june.write_text("model;mae;rmse;r2;n\nFit;3,1;4;0,1;7\nRule;2;3;0,4;7\n")
        rows = utils.metrics_table(may, june).splitlines()
        self.assertEqual(rows[2:], [
            "| Validation | Rule | 1.500 | 2.000 | 0.300 | 8 |",
            "| Validation | Fit | 1.000 | 1.200 | 0.700 | 8 |",
            "| Test | Fit | 3.100 | 4.000 | 0.100 | 7 |",
            "| Test | Rule | 2.000 | 3.000 | 0.400 | 7 |",
        ])
        may.write_text(may.read_text().replace("1.50,", "1.70,"))
        with self.assertRaisesRegex(ValueError, "conflicting copies of mae"):
            utils.metrics_table(may, june)

    def test_readability_reports_each_problem_and_continues(self):
        empty = self.root / "empty.csv"
        empty.touch()
        broken = self.root / "broken.png"
        broken.write_bytes(b"invalid image")
        good = self.root / "saved.csv"
        good.write_text("anything\n42\n")
        result = utils.check_files([self.root / "missing.csv", empty, broken, good])
        self.assertEqual(result["status"].str.split().str[0].tolist(),
                         ["Missing", "Empty", "Unreadable", "Readable"])

    def test_preview_reads_figures_relative_to_report_without_editing_it(self):
        fig, axes = utils.figure_grid(1, 1)
        self.addCleanup(utils.plt.close, fig)
        axes[0].plot([0, 1], [2, 5])
        utils.label_panel(axes[0], "Week", "Day", "Trips")
        image = self.root / "plot.png"
        fig.savefig(image)
        report = self.root / "report.md"
        text = "# My report\n\n![Weekly counts](plot.png)\n\nMy conclusion."
        report.write_text(text)
        with patch.object(utils, "display") as display:
            utils.preview_report(report)
        self.assertEqual([call.args[0].data for call in display.call_args_list],
                         ["# My report", image.read_bytes(), "My conclusion."])
        self.assertEqual(report.read_text(), text)


if __name__ == "__main__":
    unittest.main()
