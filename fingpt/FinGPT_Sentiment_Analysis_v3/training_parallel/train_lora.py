from transformers.integrations import TensorBoardCallback
from transformers import AutoTokenizer, AutoModel          # Model,Tokenizer
from transformers import TrainingArguments, Trainer

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    class _DummySummaryWriter:
        def add_scalar(self, *a, **k):
            return None
        def add_scalars(self, *a, **k):
            return None
        def add_text(self, *a, **k):
            return None
        def close(self, *a, **k):
            return None
    SummaryWriter = _DummySummaryWriter
import datasets
import torch
import os

# LoRA
# LoRA
try:
    from peft import (
        TaskType,
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        prepare_model_for_int8_training,
        set_peft_model_state_dict,
    )
except Exception:
    # Support newer/different peft versions that renamed the helper
    from peft import (
        TaskType,
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )
    try:
        # alias the kbit helper to the expected name if present
        from peft import prepare_model_for_kbit_training as prepare_model_for_int8_training
    except Exception:
        prepare_model_for_int8_training = None

# Model,Tokenizer, Datacollator
model_name = "THUDM/chatglm2-6b"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
# Ensure tokenizer has a pad token (some chat models don't); fall back to eos_token
if tokenizer.pad_token_id is None:
    if tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    else:
        # create a pad token if nothing is available
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})

# Trainer
class ModifiedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        return model(
            input_ids=inputs["input_ids"],
            labels=inputs["labels"],
        ).loss

    def prediction_step(self, model: torch.nn.Module, inputs, prediction_loss_only: bool, ignore_keys = None):
        with torch.no_grad():
            res = model(
                input_ids=inputs["input_ids"].to(model.device),
                labels=inputs["labels"].to(model.device),
            ).loss
        return (res, None, None)

    def save_model(self, output_dir=None, _internal_call=False):
        from transformers.trainer import TRAINING_ARGS_NAME

        os.makedirs(output_dir, exist_ok=True)
        torch.save(self.args, os.path.join(output_dir, TRAINING_ARGS_NAME))
        saved_params = {
            k: v.to("cpu") for k, v in self.model.named_parameters() if v.requires_grad
        }
        torch.save(saved_params, os.path.join(output_dir, "adapter_model.bin"))

def data_collator(features: list) -> dict:
    len_ids = [len(feature["input_ids"]) for feature in features]
    longest = max(len_ids)
    input_ids = []
    labels_list = []
    for ids_l, feature in sorted(zip(len_ids, features), key=lambda x: -x[0]):
        ids = feature["input_ids"]
        seq_len = feature["seq_len"]
        labels = (
            [tokenizer.pad_token_id] * (seq_len - 1) + ids[(seq_len - 1) :] + [tokenizer.pad_token_id] * (longest - ids_l)
        )
        ids = ids + [tokenizer.pad_token_id] * (longest - ids_l)
        _ids = torch.LongTensor(ids)
        labels_list.append(torch.LongTensor(labels))
        input_ids.append(_ids)
    input_ids = torch.stack(input_ids)
    labels = torch.stack(labels_list)
    return {
        "input_ids": input_ids,
        "labels": labels,
    }

class CastOutputToFloat(torch.nn.Sequential):
    def forward(self, x):
        return super().forward(x).to(torch.float32)

def main():
    
    # load data
    dataset = datasets.load_from_disk("../data/dataset_new")
    dataset = dataset.train_test_split(0.2, shuffle=True, seed = 42)

    # config
    deepspeed_config="./config.json"
    # import deepspeed
    # deepspeed.init_distributed(dist_backend = "gloo")
    training_args = TrainingArguments(
        output_dir='./finetuned_model', # 保存位置
        logging_steps = 100,
        # max_steps=10000,
        num_train_epochs = 2*4,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        weight_decay=0.01,
        warmup_steps=500,
        save_steps=500,
        fp16=True,
        # bf16=True,
        deepspeed=deepspeed_config,
            # `torch_compile` may not be supported in all environments / transformers versions
            # remove or enable manually if you know your setup supports it
        load_best_model_at_end = True,
        evaluation_strategy="steps",
        remove_unused_columns=False,

    )

    # load model
    # Load model with automatic device mapping to be more portable across setups
    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.is_parallelizable = True
    model.model_parallel = True
    model.config.use_cache = (
        False  # silence the warnings. Please re-enable for inference!
    )
    # model = prepare_model_for_int8_training(model)

    # setup peft
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=['query_key_value'],
        bias='none',
    )
    model = get_peft_model(model, peft_config)
    
    # Train
    writer = SummaryWriter()
    trainer = ModifiedTrainer(
        model=model, 
        args=training_args, 
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"], 
        data_collator=data_collator, # Data Collator
        callbacks=[TensorBoardCallback(writer)],
    )
    trainer.train()
    writer.close()
    # save model
    model.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    main()