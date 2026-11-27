"""Silences log printing during ``transformers`` training."""

from transformers.trainer_callback import ProgressCallback


class QuietProgressCallback(ProgressCallback):
    """ProgressCallback wrapper to silence log printing."""

    def on_log(self, args, state, control, logs=None, **kwargs) -> None:  # noqa: ANN001, ANN003, D102
        pass

    def on_prediction_step(  # noqa: D102
        self,
        args,  # noqa: ANN001
        state,  # noqa: ANN001
        control,  # noqa: ANN001
        eval_dataloader=None,  # noqa: ANN001
        **kwargs,  # noqa: ANN003
    ) -> None:
        pass
