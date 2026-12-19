# %%

import tiktoken as tt
import torch
from packages.mybpe.mybpe import BasicTokenizer, GPT2Tokenizer
from torch.utils.data import DataLoader, Dataset


class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_len, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt)

        for i in range(0, len(token_ids) - max_len, stride):
            input_chunk = token_ids[i : i + max_len]
            target_chunk = token_ids[i + 1 : i + max_len + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, index: int):
        return self.input_ids[index], self.target_ids[index]


def create_dataloader_v1(
    txt,
    batch_size=4,
    max_len=256,
    stride=128,
    shuffle=True,
    drop_last=True,
    num_workers=0,
):
    tokenizer = tt.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_len, stride)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, drop_last=drop_last, num_workers=num_workers
    )
    return dataloader


with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

dataloader = create_dataloader_v1(
    raw_text, batch_size=8, max_len=4, stride=4, shuffle=False
)
data_iter = iter(dataloader)
inputs, outputs = next(data_iter)
print("Inputs:\n", inputs)
print("Outputs:\n", outputs)
# %%
vocab_size = 50257
output_dim = 3
torch.manual_seed(123)
embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
print(embedding_layer.weight)
token_embeddings = embedding_layer(inputs)
print(token_embeddings)
# %%
max_len = 4
context_len = max_len
pos_embedding_layer = torch.nn.Embedding(context_len, output_dim)
print(torch.arange(context_len))
pos_embeddings = pos_embedding_layer(torch.arange(context_len))
print(pos_embeddings)

input_embeddings = token_embeddings + pos_embeddings
print(input_embeddings.shape)
