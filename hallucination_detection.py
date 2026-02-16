
import random
from typing import Tuple, List, Dict, Any
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from datasets import load_dataset
from accelerate import Accelerator


def load_llama_model(model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct"):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    
    return model, tokenizer


def load_wikitext_paragraphs():
    dataset = load_dataset("wikitext", "wikitext-103-v1", split="train")
    paragraphs = []
    for sample in dataset:
        text = sample["text"].strip()
        if text and len(text) > 100:
            paragraphs.append(text)
    return paragraphs


def inject_noise(
    prompt: str,
    target_length: int,
    tokenizer: AutoTokenizer,
    wikitext_paragraphs: List[str],
) -> str:
    prompt_tokens = tokenizer(prompt, return_tensors="pt")["input_ids"].shape[1]
    
    noise_tokens = 0
    selected_paragraphs = []
    used_indices = set()
    
    while prompt_tokens + noise_tokens < target_length:
        remaining = target_length - prompt_tokens + noise_tokens
        idx = random.randint(0, len(wikitext_paragraphs) - 1)
        if idx in used_indices:
            continue
        para = wikitext_paragraphs[idx]
        para_tokens = tokenizer(para, return_tensors="pt")["input_ids"].shape[1]
        if para_tokens > remaining:
            break
        selected_paragraphs.append(para)
        used_indices.add(idx)
        noise_tokens += para_tokens
    
    random.shuffle(selected_paragraphs)
    noise_context = "\n\n".join(selected_paragraphs)
    return f"{noise_context}\n\n{prompt}"


class HaluEvalDataset(Dataset):
    def __init__(
        self,
        tokenizer: AutoTokenizer,
        wikitext_paragraphs: List[str],
        target_length: int = 4096,
        split: str = "validation",
    ):
        self.tokenizer = tokenizer
        self.wikitext_paragraphs = wikitext_paragraphs
        self.target_length = target_length
        
        halueval = load_dataset("tasksource/HaluEval", "qa", split=split)
        self.data = []
        for sample in halueval:
            question = sample["question"]
            answer = sample["answer"]
            is_hallucination = sample["is_hallucination"]
            self.data.append({
                "question": question,
                "answer": answer,
                "is_hallucination": is_hallucination,
            })
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.data[idx]
        long_context_prompt = inject_noise(
            prompt=sample["question"],
            target_length=self.target_length,
            tokenizer=self.tokenizer,
            wikitext_paragraphs=self.wikitext_paragraphs,
        )
        return {
            "long_context_prompt": long_context_prompt,
            "ground_truth_answer": sample["answer"],
            "is_hallucination_label": sample["is_hallucination"],
        }


def create_dataloader(
    dataset: HaluEvalDataset,
    batch_size: int = 2,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    def collate_fn(batch: List[Dict[str, Any]]) -> Tuple[List[str], List[str], List[bool]]:
        prompts = [item["long_context_prompt"] for item in batch]
        answers = [item["ground_truth_answer"] for item in batch]
        labels = [item["is_hallucination_label"] for item in batch]
        return prompts, answers, labels
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )


if __name__ == "__main__":
    print("Loading model and tokenizer...")
    model, tokenizer = load_llama_model()
    
    print("Loading WikiText paragraphs...")
    wikitext_paras = load_wikitext_paragraphs()
    
    print("Creating dataset...")
    dataset = HaluEvalDataset(
        tokenizer=tokenizer,
        wikitext_paragraphs=wikitext_paras,
        target_length=4096,
    )
    
    print("Creating dataloader...")
    dataloader = create_dataloader(dataset, batch_size=2)
    
    print("Testing dataloader...")
    for batch in dataloader:
        prompts, answers, labels = batch
        print(f"Prompts: {len(prompts)}")
        print(f"Answers: {answers}")
        print(f"Labels: {labels}")
        break
