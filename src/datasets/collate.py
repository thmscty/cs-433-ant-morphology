import torch


def collate_fn(dataset_items: list[dict]):
    """Stack tensors and numbers, keeping image names as a list."""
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
