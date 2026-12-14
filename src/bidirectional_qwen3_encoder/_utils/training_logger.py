"""Writes ``transformers`` training metrics to CSV and plots them.

Plotting needs the optional ``plot`` extra (seaborn). Without it, only
the CSV is written.
"""

import csv
import importlib.util
import logging
from dataclasses import MISSING, asdict, dataclass, fields
from operator import attrgetter
from pathlib import Path

logger = logging.getLogger(__name__)

FIGSIZE = (12, 6)
PLOT_STYLE = "whitegrid"
PLOT_COLORS = {
    "loss": "blue",
    "eval_loss": "orange",
    "grad_norm": "red",
    "eval_sts_spearman_cosine": "purple",
}
DEFAULT_COLOR = "green"


@dataclass
class TrainingRecord:
    """Metrics of a single logging step.

    Field names match the keys in the trainer's ``log_history``.
    """

    loss: float
    eval_loss: float
    grad_norm: float


@dataclass
class STSTrainingRecord(TrainingRecord):
    """``TrainingRecord`` with the Spearman correlation on STS.

    Matches the metric of an ``EmbeddingSimilarityEvaluator`` named
    ``"sts"``, which the trainer logs as ``eval_sts_spearman_cosine``.
    """

    eval_sts_spearman_cosine: float


class TrainingLogger:
    """Saves a trainer's log history as a CSV file and metric plots.

    Output goes to ``<log_path>/training_logs``: one CSV with a row per
    step and, if seaborn is installed, one PNG line plot per field of
    ``record_cls``.

    Args:
        log_path: Directory in which the log folder is created.
        record_cls: Record type whose fields select the logged metrics.
    """

    LOG_FOLDER = "training_logs"
    LOG_FILE_NAME = "training_logs.csv"

    def __init__(
        self,
        log_path: Path,
        record_cls: type[TrainingRecord] = TrainingRecord,
    ) -> None:
        self._log_path = Path.joinpath(log_path, self.LOG_FOLDER)
        self._log_path.mkdir(parents=True, exist_ok=True)
        self._csv_path = Path.joinpath(self._log_path, self.LOG_FILE_NAME)
        self._record_cls = record_cls

    def _parse_logs(self, logs: list[dict]) -> list[TrainingRecord]:
        names = {f.name for f in fields(self._record_cls)}
        required = {
            f.name
            for f in fields(self._record_cls)
            if f.default is MISSING and f.default_factory is MISSING
        }
        by_step: dict[int, dict] = {}
        for log in logs:
            merged = by_step.setdefault(log["step"], {})
            merged.update({k: v for k, v in log.items() if k in names})
        return [
            self._record_cls(**values)
            for _, values in sorted(by_step.items())
            if required <= values.keys()
        ]

    def _write_logs(self, records: list[TrainingRecord]) -> None:
        with open(self._csv_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=[field.name for field in fields(self._record_cls)]
            )
            writer.writeheader()
            writer.writerows(asdict(record) for record in records)

    def _plot(self, metric: str, data: list[float]) -> None:
        import seaborn as sns
        from matplotlib.figure import Figure

        fig = Figure(figsize=FIGSIZE)
        with sns.axes_style(PLOT_STYLE):
            ax = fig.subplots()
        sns.lineplot(
            x=range(len(data)),
            y=data,
            color=PLOT_COLORS.get(metric, DEFAULT_COLOR),
            ax=ax,
        )
        ax.tick_params(axis="x", bottom=True, labelbottom=False)
        ax.set(title=metric, xlabel="", ylabel=metric)
        fig.savefig(Path.joinpath(self._log_path, f"{metric}.png"))

    def __call__(self, logs: list[dict]) -> None:
        """Write the logs to CSV and plot each metric.

        Entries are merged by step. Steps missing a required field of
        ``record_cls`` are skipped.

        Args:
            logs: Log entries, e.g. ``trainer.state.log_history``.
        """
        records = self._parse_logs(logs=logs)
        self._write_logs(records=records)

        if importlib.util.find_spec("seaborn") is None:
            logger.info(
                "seaborn is not installed; skipping training plots. "
                "Install the 'plot' extra to enable them."
            )
            return

        for f in fields(self._record_cls):
            self._plot(
                metric=f.name,
                data=list(map(attrgetter(f.name), records)),
            )
