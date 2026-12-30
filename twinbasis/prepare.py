"""Reproduce the eight SuperNI splits and encode them with Qwen2.5 or Llama 3.2 Instruct."""

import argparse
import hashlib
import json
import random
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

COMMIT = "55a365637381ce7f3748fa2eac7aef1a113bbb82"
TASK_FILES = (
    "task075_squad1.1_answer_generation.json",
    "task1219_ted_translation_en_es.json",
    "task1420_mathqa_general.json",
    "task1423_mathqa_geometry.json",
    "task288_gigaword_summarization.json",
    "task512_twitter_emotion_classification.json",
    "task835_mathdataset_answer_generation.json",
    "task861_asdiv_addsub_question_answering.json",
)
# Hashes of the original JSONL, including row order, messages, IDs and references.
SPLIT_SHA256 = {
    "test.jsonl": "708163b88ee5185da3be655b701473b4d9924428d357c90504b224b3cb29972e",
    "test_references.jsonl": "820052ed4c0f21efe5e9f6602b39c98e90f9f8034ff40eb1b71eb916a7084635",
    "train.jsonl": "d4bd455306f0b4fa6fc2ad0478e6228c48c49a7f9ff06aacc502f887472ecdfd",
    "validation.jsonl": "5ba37cbfaf6438fc62f948b1dff237f6c6a1fb2354e8c5bf095a83ef0b11fa49",
    "validation_references.jsonl": "9000f6cd6e2ed9837f30f2399d9a744bbe0cdc080c2d1f5aa0cb8e7bfd7b6ae1",
}
SPLITS = ("train", "validation", "test")
SEED = 42
DATE_STRING = "03 Dec 2026"
# Original model inputs before adding the text fields used by the scorer.
TOKEN_SHA256 = {
    151645: {
        "train": "2ce600e5b4c3cec683eba313a2f9854a56703c6ff87310432f7436e6aed82a0e",
        "validation": "de8b23bdf41a9760fa4921baeb06620829142828808999ae95605021516dd0d9",
        "test": "7b34d07e70438935848debea3b4e9793ab62b6f07861860773674e9bd40d01e0",
    },
    128009: {
        "train": "8951c94c2cae84c047d7c9644077ea1ddb4d0171970c11c42f52263cfa5bcc60",
        "validation": "45246a4cfe55215ffa935e1ae837a873478fab555c3fd606a6086a7bbafce4a4",
        "test": "c770067ce2a91e922f067353669877ef796df53ca6929276ac7102709e10114f",
    },
}
# Largest-remainder 80/10/10 quotas stratified by emotion, with seeded tie breaks.
EMOTION_COUNTS = {
    "anger": (457, 57, 58),
    "fear": (457, 57, 57),
    "joy": (458, 57, 57),
    "love": (457, 57, 57),
    "sadness": (457, 57, 57),
    "surprise": (457, 58, 57),
}


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def squad_titles(squad):
    """Recover SQuAD article groups from the original passage and question."""
    titles = {}
    for name in ("train-v1.1.json", "dev-v1.1.json"):
        for article in json.loads((squad / name).read_bytes())["data"]:
            for paragraph in article["paragraphs"]:
                for question in paragraph["qas"]:
                    key = normalize(
                        f"Passage: {paragraph['context']} Question: {question['question']}"
                    )
                    if titles.setdefault(key, article["title"]) != article["title"]:
                        raise ValueError("Ambiguous SQuAD article")
    return titles


def targets(size):
    weights = (8, 1, 1)
    result = [size * w // 10 for w in weights]
    order = sorted(range(3), key=lambda i: size * weights[i] % 10, reverse=True)
    for i in order[: size - sum(result)]:
        result[i] += 1
    return result


def assign(groups, rng, quotas=None):
    """Place entire groups where they reduce weighted count error the most."""
    quotas = quotas or targets(sum(map(len, groups.values())))
    counts = [0, 0, 0]
    entries = sorted(groups.items())
    rng.shuffle(entries)
    entries.sort(key=lambda pair: len(pair[1]), reverse=True)
    for key, items in entries:
        index = max(range(3), key=lambda i: (2 * (quotas[i] - counts[i]) - len(items)) / quotas[i])
        counts[index] += len(items)
        yield SPLITS[index], key, items


def group_id(task, text):
    return task + ":" + hashlib.sha256(text.encode()).hexdigest()


def make_record(task, source, item, group, split):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": source["Definition"][0] + "\n\n" + item["input"]},
    ]
    if split == "train":
        messages.append({"role": "assistant", "content": item["output"][0]})
    return {
        "id": task + ":" + item["id"],
        "source_id": item["id"],
        "task_id": task,
        "group_id": group,
        "input": item["input"],
        "messages": messages,
        "references": item["output"],
    }


def rebuild(tasks, squad):
    """Replay the successive freezes in the original experiment."""
    sources = {name.split("_")[0]: json.loads((tasks / name).read_bytes()) for name in TASK_FILES}
    titles = squad_titles(squad)
    rows = {s: [] for s in SPLITS}

    def append(task, groups, rng, *, hashed=False, quotas=None):
        for split, key, items in assign(groups, rng, quotas):
            gid = key if hashed else group_id(task, key)
            rows[split].extend(make_record(task, sources[task], x, gid, split) for x in items)

    # Two tasks removed during dataset design occupied slots in earlier shuffles.
    # Replaying those slots preserves the retained examples and their exact order.
    def shuffle(rng, removed_counts):
        for split, extra in zip(SPLITS, removed_counts):
            rows[split].extend([None] * extra)
            rng.shuffle(rows[split])
            rows[split] = [row for row in rows[split] if row is not None]

    rng = random.Random(SEED)
    for task in ("task075", "task1219", "task1420", "task288", "task841", "task861"):
        if task == "task841":
            # 4,014 distinct groups, placed before task861 in the original draft.
            rng.shuffle(list(range(4014)))
            for split, count in zip(SPLITS, (3211, 402, 401)):
                rows[split].extend([None] * count)
            continue
        groups = defaultdict(list)
        for item in sources[task]["Instances"]:
            text = normalize(item["input"])
            key = titles[text] if task == "task075" else text
            groups[group_id(task, key)].append(item)
        append(task, groups, rng, hashed=True)
    shuffle(rng, (0, 0, 0))

    for task in ("task1423", "task835"):
        groups = defaultdict(list)
        for item in sources[task]["Instances"]:
            text = unicodedata.normalize("NFKC", item["input"])
            if task == "task1423":
                text = text.partition("\nOptions:")[0].removeprefix("Problem:")
            groups[" ".join(re.findall(r"\w+|[^\w\s]", text.casefold()))].append(item)
        append(task, groups, random.Random(SEED))
    shuffle(random.Random(SEED), (160, 20, 20))  # task1572

    by_label = defaultdict(lambda: defaultdict(list))
    for item in sources["task512"]["Instances"]:
        text = unicodedata.normalize("NFKC", item["input"]).casefold()
        key = " ".join(re.findall(r"[^\W_]+", text))
        by_label[item["output"][0]][key].append(item)
    rng = random.Random(SEED)
    for label, quotas in EMOTION_COUNTS.items():
        append("task512", by_label[label], rng, quotas=quotas)
    shuffle(random.Random(SEED), (0, 0, 0))
    return rows


def read_splits(data):
    """Read existing untokenized splits with separate validation/test answers."""
    rows = {}
    for split in SPLITS:
        with (data / f"{split}.jsonl").open(encoding="utf-8") as stream:
            rows[split] = list(map(json.loads, stream))
        if split != "train":
            with (data / f"{split}_references.jsonl").open(encoding="utf-8") as stream:
                for row, ref in zip(rows[split], map(json.loads, stream), strict=True):
                    if (row["id"], row["task_id"]) != (ref["id"], ref["task_id"]):
                        raise ValueError(f"Reference mismatch for {row['id']}")
                    row["references"] = ref["references"]
    return rows


def json_line(row):
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def verify_splits(rows):
    for split in SPLITS:
        questions, answers = hashlib.sha256(), hashlib.sha256()
        for row in rows[split]:
            record = row.copy()
            if split != "train":
                refs = record.pop("references")
                answers.update(
                    json_line({"id": row["id"], "task_id": row["task_id"], "references": refs})
                )
            questions.update(json_line(record))
        if questions.hexdigest() != SPLIT_SHA256[f"{split}.jsonl"]:
            raise ValueError(f"Unexpected {split} data. Use SuperNI commit {COMMIT}.")
        if split != "train" and answers.hexdigest() != SPLIT_SHA256[f"{split}_references.jsonl"]:
            raise ValueError(f"Unexpected {split} references.")


def tokenize(row, tokenizer, *, train):
    """Encode prompt and answer separately, preserving the inference prefix exactly."""
    llama = tokenizer.eos_token_id == 128009
    kwargs = {"date_string": DATE_STRING} if llama else {}

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False, truncation=False)

    messages = row["messages"]
    prompt = tokenizer.apply_chat_template(
        messages[:2], tokenize=False, add_generation_prompt=True, **kwargs
    )
    prefix = encode(prompt)
    keys = (
        ("id", "task_id", "source_id", "group_id")
        if llama
        else ("id", "source_id", "task_id", "group_id")
    )
    item = {key: row[key] for key in keys}
    item.update(input_ids=prefix, prompt_tokens=len(prefix))
    if train:
        answer = row["references"][0]
        full = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, **kwargs
        )
        suffix = "" if llama else "\n"
        if full != prompt + answer + tokenizer.eos_token + suffix:
            raise ValueError(f"Unexpected chat-template ending for {row['id']}")
        response = encode(answer) + [tokenizer.eos_token_id]
        tail = [] if llama else encode(suffix)
        ids = prefix + response + tail
        if len(ids) > 1536:
            raise ValueError(f"Training sequence exceeds 1536 tokens for {row['id']}")
        item.update(
            input_ids=ids,
            response_tokens=len(response),
            labels=[-100] * len(prefix) + response + [-100] * len(tail),
        )
    else:
        # Scoring metadata never enters the prompt.
        item.update(input=row["input"], references=row["references"])
    return item


def prepare(rows, model, output):
    from transformers import AutoTokenizer, __version__

    verify_splits(rows)
    tok = AutoTokenizer.from_pretrained(model)
    if tok.eos_token_id == 128009:
        pad = tok.convert_tokens_to_ids("<|finetune_right_pad_id|>")
        if pad != 128004 or tok.bos_token_id != 128000:
            raise ValueError("Unexpected Llama tokenizer")
        if not tok.chat_template or "date_string" not in tok.chat_template:
            raise ValueError("Expected Llama 3.2 Instruct chat template with date_string")
        stops = [128001, 128008, 128009]
    elif tok.eos_token_id == 151645 and tok.eos_token == "<|im_end|>":
        pad = tok.pad_token_id
        stops = [151645, 151643]
    else:
        raise ValueError("Expected Qwen2.5-Instruct or Llama-3.2-Instruct tokenizer")
    manifest = {
        "source_commit": COMMIT,
        "source_sha256": SPLIT_SHA256,
        "seed": SEED,
        "model": str(model),
        "transformers": __version__,
        "chat_template_sha256": hashlib.sha256(tok.chat_template.encode()).hexdigest(),
        "eos_token_id": tok.eos_token_id,
        "pad_token_id": pad,
        "generation_stop_ids": stops,
        "counts": {split: len(rows[split]) for split in SPLITS},
        "counts_by_task": {},
        "output_sha256": {},
    }
    if tok.eos_token_id == 128009:
        manifest["chat_template_date_string"] = DATE_STRING
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as directory:
        stage = Path(directory)
        for split in SPLITS:
            counts = Counter(row["task_id"] for row in rows[split])
            for task, count in counts.items():
                manifest["counts_by_task"].setdefault(task, {})[split] = count
            path = stage / f"{split}.jsonl"
            digest = hashlib.sha256()
            inputs = hashlib.sha256()
            with path.open("wb") as stream:
                for row in rows[split]:
                    item = tokenize(row, tok, train=split == "train")
                    line = json_line(item)
                    digest.update(line)
                    stream.write(line)
                    if split != "train":
                        del item["input"], item["references"]
                    inputs.update(line if split == "train" else json_line(item))
            if inputs.hexdigest() != TOKEN_SHA256[tok.eos_token_id][split]:
                raise ValueError(
                    f"Original {split} tokens differ. Check tokenizer and chat template versions."
                )
            manifest["output_sha256"][path.name] = digest.hexdigest()
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        for name in [*manifest["output_sha256"], "manifest.json"]:
            (stage / name).replace(output / name)
    return manifest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--tasks", type=Path, help="SuperNI raw or tasks directory")
    source.add_argument(
        "--data", type=Path, help="Existing untokenized splits with separate references"
    )
    cli.add_argument("--squad", type=Path, help="SQuAD train-v1.1.json and dev-v1.1.json directory")
    cli.add_argument("--model", required=True, help="Tokenizer directory or Hugging Face model ID")
    cli.add_argument("--output", required=True, type=Path, help="Directory for tokenized splits")
    args = cli.parse_args()
    if args.tasks and not args.squad:
        cli.error("--tasks requires --squad for article-level grouping")
    if args.data and args.output.resolve() == args.data.resolve():
        cli.error("--output must differ from the untokenized --data directory")
    rows = read_splits(args.data) if args.data else rebuild(args.tasks, args.squad)
    print(json.dumps(prepare(rows, args.model, args.output), indent=2))


if __name__ == "__main__":
    main()
