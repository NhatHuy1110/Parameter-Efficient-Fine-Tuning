import numpy as np
from transformers import Trainer, TrainingArguments

def create_trainer(
        model,
        tokenizer,
        train_dataset,
        eval_dataset,
        output_dir="results",
        lr=2e-4,
        batch_size = 16,
        eval_batch_size=32,
        epochs=3,
):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = (preds == labels).mean()
        return {"accuracy": acc}
    
    trainer = Trainer(
        model = model,
        args = TrainingArguments(
            output_dir = output_dir,
            learning_rate = lr,
            num_train_epochs = epochs,
            per_device_train_batch_size = batch_size,
            per_device_eval_batch_size = eval_batch_size,
            logging_steps = 50,
            save_steps=500,
            eval_steps=500,
            report_to = "None",
            load_best_model_at_end=False
        ),
        train_dataset = train_dataset,
        eval_dataset = eval_dataset,
        tokenizer = tokenizer,
        compute_metrics = compute_metrics
    )
    return trainer