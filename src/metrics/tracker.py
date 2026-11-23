class MetricTracker:
    """
    Class to aggregate metrics from many batches.

    Uses plain dicts instead of a pandas DataFrame so it works with any
    pandas version (pandas >= 3.0 rejects in-place writes and torch values).
    """

    def __init__(self, *keys, writer=None):
        """
        Args:
            *keys (list[str]): list (as positional arguments) of metric
                names (may include the names of losses)
            writer (WandBWriter | CometMLWriter | None): experiment tracker.
                Not used in this code version. Can be used to log metrics
                from each batch.
        """
        self.writer = writer
        self._keys = list(keys)
        self.reset()

    def reset(self):
        """
        Reset all metrics after epoch end.
        """
        self._total = {key: 0.0 for key in self._keys}
        self._counts = {key: 0 for key in self._keys}

    def update(self, key, value, n=1):
        """
        Update metrics with new value.

        Args:
            key (str): metric name.
            value (float | torch.Tensor): metric value on the batch.
            n (int): how many times to count this value.
        """
        # if self.writer is not None:
        #     self.writer.add_scalar(key, value)
        value = value.item() if hasattr(value, "item") else float(value)
        self._total[key] += value * n
        self._counts[key] += n

    def avg(self, key):
        """
        Return average value for a given metric.

        Args:
            key (str): metric name.
        Returns:
            average_value (float): average value for the metric.
        """
        count = self._counts[key]
        return self._total[key] / count if count else 0.0

    def result(self):
        """
        Return average value of each metric.

        Returns:
            average_metrics (dict): dict, containing average metrics
                for each metric name.
        """
        return {key: self.avg(key) for key in self._keys}

    def keys(self):
        """
        Return all metric names defined in the MetricTracker.

        Returns:
            metric_keys (list[str]): all metric names.
        """
        return list(self._keys)
