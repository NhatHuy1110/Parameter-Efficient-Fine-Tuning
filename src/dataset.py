from datasets import load_dataset
from transformers import AutoTokenizer

def load_sst2(model_name="bert-base-uncased", max_length=128, train_size=None):

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    ds = load_dataset("glue", "sst2")

    def tokenize(batch):
        return tokenizer(
            batch["sentence"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    ds = ds.map(tokenize, batched=True)
    ds = ds.rename_column("label", "labels")
    ds.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
    )

    if train_size:
        ds["train"] = ds["train"].shuffle(seed=42).select(range(train_size))

    return ds, tokenizer
