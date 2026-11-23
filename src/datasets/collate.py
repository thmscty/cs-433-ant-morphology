import torch


def collate_fn(dataset_items: list[dict]):
    """
    Collate dataset items into a batch.

    Generic version: tensors of equal shape are stacked, numbers become a
    tensor, anything else (e.g. image names) is kept as a list.
    Works for both the template example and AntLandmarkDataset.

    Args:
        dataset_items (list[dict]): list of objects from
            dataset.__getitem__.
    Returns:
        result_batch (dict): dict, containing batch-version of the tensors.
    """
    result_batch = {}
    for key in dataset_items[0].keys():
        values = [item[key] for item in dataset_items]
        first = values[0]
        if isinstance(first, torch.Tensor):
            result_batch[key] = torch.stack(values)
        elif isinstance(first, (int, float)):
            result_batch[key] = torch.tensor(values)
        else:
            result_batch[key] = values
    return result_batch
