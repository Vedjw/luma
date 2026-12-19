import tiktoken as tt
import torch
from torch.utils.data import DataLoader, Dataset


class GPTDatasetV1(Dataset):
    """
    Dataset for autoregressive GPT training.

    Each sample consists of:
        Input:  [t1, t2, t3, ..., tN]
        Target: [t2, t3, t4, ..., tN+1]
    """

    def __init__(self, txt, tokenizer, max_len, stride):

        if max_len <= 0:
            raise ValueError("max_len must be positive.")

        if stride <= 0:
            raise ValueError("stride must be positive.")

        token_ids = tokenizer.encode(txt)

        self.token_ids = torch.tensor(token_ids, dtype=torch.long)

        self.max_len = max_len
        self.stride = stride

        if len(self.token_ids) <= max_len:
            raise ValueError(
                f"Text contains {len(self.token_ids)} tokens, "
                f"but at least {max_len + 1} are required."
            )

        # Starting positions of all training sequences.
        self.starts = range(0, len(self.token_ids) - max_len, stride)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index: int):

        start = self.starts[index]
        end = start + self.max_len

        input_chunk = self.token_ids[start:end]
        target_chunk = self.token_ids[start + 1 : end + 1]

        return input_chunk, target_chunk


def create_dataloader_v1(
    txt,
    batch_size=4,
    max_len=256,
    stride=128,
    shuffle=True,
    drop_last=True,
    num_workers=0,
    tokenizer=None,
):

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    if tokenizer is None:
        tokenizer = tt.get_encoding("gpt2")

    dataset = GPTDatasetV1(txt=txt, tokenizer=tokenizer, max_len=max_len, stride=stride)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )

    return dataloader
