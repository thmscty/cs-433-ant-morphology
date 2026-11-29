import pandas as pd
import torch
from tqdm.auto import tqdm

from src.metrics.tracker import MetricTracker
from src.metrics.wl_metrics import landmarks_to_px, predicted_wl_mm
from src.trainer.base_trainer import BaseTrainer
from src.utils.auto_scale import add_auto_scale, auto_scale_metrics, load_scale_table
from src.utils.io_utils import ROOT_PATH


class Inferencer(BaseTrainer):
    """
    Inferencer (Like Trainer but for Inference) class

    The class is used to process data without
    the need of optimizers, writers, etc.
    Required to evaluate the model on the dataset, save predictions, etc.
    """

    def __init__(
        self,
        model,
        config,
        device,
        dataloaders,
        save_path,
        metrics=None,
        batch_transforms=None,
        skip_model_load=False,
    ):
        """
        Initialize the Inferencer.

        Args:
            model (nn.Module): PyTorch model.
            config (DictConfig): run config containing inferencer config.
            device (str): device for tensors and model.
            dataloaders (dict[DataLoader]): dataloaders for different
                sets of data.
            save_path (str): path to save model predictions and other
                information.
            metrics (dict): dict with the definition of metrics for
                inference (metrics[inference]). Each metric is an instance
                of src.metrics.BaseMetric.
            batch_transforms (dict[nn.Module] | None): transforms that
                should be applied on the whole batch. Depend on the
                tensor name.
            skip_model_load (bool): if False, require the user to set
                pre-trained checkpoint path. Set this argument to True if
                the model desirable weights are defined outside of the
                Inferencer Class.
        """
        assert (
            skip_model_load or config.inferencer.get("from_pretrained") is not None
        ), "Provide checkpoint or set skip_model_load=True"

        self.config = config
        self.cfg_trainer = self.config.inferencer

        self.device = device

        self.model = model
        self.batch_transforms = batch_transforms

        # define dataloaders
        self.evaluation_dataloaders = {k: v for k, v in dataloaders.items()}

        # path definition

        self.save_path = save_path
        self.auto_scales = None
        self.auto_scale_enabled = config.inferencer.get("auto_scale_path") is not None
        if self.auto_scale_enabled:
            scale_path = ROOT_PATH / config.inferencer.auto_scale_path
            self.auto_scales = load_scale_table(scale_path)
            if self.auto_scales is None:
                print(
                    "Automatic scales unavailable: export missing or unfinished. "
                    "Finish the root 02_extract_scale.ipynb export section. "
                    "Manual-scale predictions remain available."
                )

        # define metrics
        self.metrics = metrics
        if self.metrics is not None:
            self.evaluation_metrics = MetricTracker(
                *[m.name for m in self.metrics["inference"]],
                writer=None,
            )
        else:
            self.evaluation_metrics = None

        if not skip_model_load:
            # init model
            self._from_pretrained(config.inferencer.get("from_pretrained"))

    def run_inference(self):
        """
        Run inference on each partition.

        Returns:
            part_logs (dict): part_logs[part_name] contains logs
                for the part_name partition.
        """
        part_logs = {}
        for part, dataloader in self.evaluation_dataloaders.items():
            logs = self._inference_part(part, dataloader)
            part_logs[part] = logs
        return part_logs

    def process_batch(self, batch_idx, batch, metrics, part):
        """
        Run batch through the model, compute metrics, and
        save predictions to disk.

        Save directory is defined by save_path in the inference
        config and current partition.

        Args:
            batch_idx (int): the index of the current batch.
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type
                of the partition (train or inference).
            part (str): name of the partition. Used to define proper saving
                directory.
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform)
                and model outputs.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        outputs = self.model(**batch)
        batch.update(outputs)

        if metrics is not None:
            for met in self.metrics["inference"]:
                metrics.update(met.name, met(**batch))

        if "pred_landmarks" in batch:
            self._collect_landmark_predictions(batch)
            return batch

        # Some saving logic. This is an example
        # Use if you need to save predictions on disk

        batch_size = batch["logits"].shape[0]
        current_id = batch_idx * batch_size

        for i in range(batch_size):
            # clone because of
            # https://github.com/pytorch/pytorch/issues/1995
            logits = batch["logits"][i].clone()
            label = batch["labels"][i].clone()
            pred_label = logits.argmax(dim=-1)

            output_id = current_id + i

            output = {
                "pred_label": pred_label,
                "label": label,
            }

            if self.save_path is not None:
                # you can use safetensors or other lib here
                torch.save(output, self.save_path / part / f"output_{output_id}.pth")

        return batch

    def _inference_part(self, part, dataloader):
        """
        Run inference on a given partition and save predictions

        Args:
            part (str): name of the partition.
            dataloader (DataLoader): dataloader for the given partition.
        Returns:
            logs (dict): metrics, calculated on the partition.
        """

        self.is_train = False
        self.model.eval()

        self.evaluation_metrics.reset()
        self._prediction_rows = []

        # create Save dir
        if self.save_path is not None:
            (self.save_path / part).mkdir(exist_ok=True, parents=True)

        with torch.no_grad():
            for batch_idx, batch in tqdm(
                enumerate(dataloader),
                desc=part,
                total=len(dataloader),
            ):
                batch = self.process_batch(
                    batch_idx=batch_idx,
                    batch=batch,
                    part=part,
                    metrics=self.evaluation_metrics,
                )

        logs = self.evaluation_metrics.result()
        if self._prediction_rows:
            predictions = pd.DataFrame(self._prediction_rows)
            if self.auto_scale_enabled:
                predictions = add_auto_scale(predictions, self.auto_scales)
                logs.update(auto_scale_metrics(predictions))
            if self.save_path is not None:
                out = self.save_path / part / "predictions.csv"
                predictions.to_csv(out, index=False)
                print(f"Saved {len(predictions)} predictions to {out}")

        return logs

    def _collect_landmark_predictions(self, batch):
        """
        Store per-image landmark predictions (original image pixels,
        origin top-left) and WL in mm for the predictions CSV.
        """
        points = landmarks_to_px(batch["pred_landmarks"], batch["orig_size"])
        pred_wl = predicted_wl_mm(
            batch["pred_landmarks"], batch["orig_size"], batch["px_per_mm"]
        )
        points = points.cpu().numpy()
        pred_wl = pred_wl.cpu().numpy()
        true_wl = batch["wl_mm"].cpu().numpy()
        for i, name in enumerate(batch["image_name"]):
            self._prediction_rows.append(
                {
                    "image": name,
                    "pred_x1": points[i, 0, 0],
                    "pred_y1": points[i, 0, 1],
                    "pred_x2": points[i, 1, 0],
                    "pred_y2": points[i, 1, 1],
                    "pred_wl_mm": pred_wl[i],
                    "true_wl_mm": true_wl[i],
                    "abs_err_mm": abs(pred_wl[i] - true_wl[i]),
                }
            )
