"""Score the eight SuperNI tasks on a 0–100 scale, with equal weight per task."""

import re
import statistics
import string
from collections import Counter, defaultdict
from fractions import Fraction
from importlib.metadata import version


_ANSWER_LABEL = re.compile(
    r"^(?:(?:the\s+)?(?:final\s+|correct\s+)?answer\s*(?:[:：=]\s*|\bis\b\s*[:：]?\s*)"
    r"|(?:最终|正确)?答案\s*(?:[:：=]|是|为)\s*)",
    re.IGNORECASE,
)
_CHOICE = re.compile(r"(?:\(([a-e])\)|\[([a-e])\]|([a-e])\)?)[.!。]?", re.ASCII | re.I)
_UINT = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
_NUMBER = re.compile(rf"[+-]?(?:{_UINT}\s*/\s*{_UINT}|{_UINT}(?:\.[0-9]+)?|\.[0-9]+)")
_PUNCT = str.maketrans("", "", string.punctuation)
EMOTIONS = ("sadness", "joy", "love", "anger", "fear", "surprise")
_BASE = re.compile(r"^\s*In base ([0-9]{1,2}),", re.I)


def choice(x):
    """Return the single selected letter, or None for invalid/ambiguous text."""
    if not isinstance(x, str):
        return None
    answer = _ANSWER_LABEL.sub("", x.strip(), count=1)
    match = _CHOICE.fullmatch(answer)
    if match:
        return next(letter.lower() for letter in match.groups() if letter is not None)
    return None


def answer_text(x):
    """Read a stand-alone answer or one unambiguous, explicitly labelled final line."""
    if not isinstance(x, str):
        return None
    text = x.strip()
    lines = text.splitlines()
    if len(lines) > 1 and _ANSWER_LABEL.match(lines[-1].strip()):
        # An explicitly labelled final line may follow a calculation. Multiple
        # answer declarations do not pick a unique result.
        if any(_ANSWER_LABEL.match(line.strip()) for line in lines[:-1]):
            return None
        text = lines[-1].strip()
    answer = _ANSWER_LABEL.sub("", text, count=1).replace("−", "-")
    if answer.endswith((".", "。")):
        answer = answer[:-1]
    return answer


def number(x):
    """Read one signed integer, decimal, or fraction as an exact value."""
    answer = answer_text(x)
    if answer is None or not _NUMBER.fullmatch(answer):
        return None
    compact = re.sub(r"[\s,]", "", answer)
    try:
        return Fraction(compact)
    except (ValueError, ZeroDivisionError):
        return None


def math_answer(x, question):
    base = _BASE.match(question)
    if not base:
        return number(x)
    answer = answer_text(x)
    if answer is None or not re.fullmatch(r"[+-]?[0-9a-zA-Z]+", answer):
        return None
    try:
        return int(answer, int(base.group(1)))
    except ValueError:
        return None


def emotion(x):
    answer = answer_text(x)
    if answer is None:
        return None
    answer = answer.casefold()
    return answer if answer in EMOTIONS else None


def _normalize_squad(text):
    # Ordering and ASCII punctuation match the official SQuAD v1.1 scorer.
    text = text.lower().translate(_PUNCT)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def squad_scores(text, refs):
    """Return the best exact match and best token F1 across all references."""
    if not isinstance(text, str) or not text.strip():
        return 0.0, 0.0
    pred = _normalize_squad(text)
    pred_words = pred.split()
    pred_counts = Counter(pred_words)
    best_em = best_f1 = 0.0
    for ref in refs:
        gold = _normalize_squad(ref)
        best_em = max(best_em, float(gold == pred))
        gold_words = gold.split()
        overlap = sum((pred_counts & Counter(gold_words)).values())
        if overlap:
            f1 = 2 * overlap / (len(pred_words) + len(gold_words))
            best_f1 = max(best_f1, f1)
    return best_em, best_f1


PRIMARY = {
    "task1420": "accuracy",
    "task861": "accuracy",
    "task1219": "BLEU",
    "task1423": "accuracy",
    "task835": "accuracy",
    "task512": "accuracy",
    "task075": "F1",
    "task288": "ROUGE-L",
}


def score_task(task, pairs):
    preds, refs, questions = zip(*pairs)
    result = {"n": len(pairs), "empty": sum(not pred for pred in preds), "primary": PRIMARY[task]}
    if PRIMARY[task] == "accuracy":
        parsers = {"task1420": choice, "task1423": choice, "task861": number, "task512": emotion}
        correct = invalid = 0
        emotion_pairs = []
        for pred, answers, question in pairs:
            if task == "task835":
                target = [math_answer(ref, question) for ref in answers]
                value = math_answer(pred, question)
            else:
                parse = parsers[task]
                target = [parse(ref) for ref in answers]
                value = parse(pred)
            if not target or None in target:
                raise ValueError(f"Invalid reference for {task}: {answers!r}")
            invalid += value is None
            correct += value is not None and value in target
            if task == "task512":
                if len(set(target)) != 1:
                    raise ValueError("Emotion classification requires one target class per item")
                emotion_pairs.append((target[0], value))
        result.update(correct=correct, invalid=invalid, accuracy=100 * correct / len(pairs))
        if task == "task512":
            f1 = {}
            for label in EMOTIONS:
                true_positive = sum(g == p == label for g, p in emotion_pairs)
                total = sum((g == label) + (p == label) for g, p in emotion_pairs)
                f1[label] = 200 * true_positive / total if total else 0.0
            result["macro_F1"] = statistics.mean(f1.values())
    elif task == "task1219":
        if any(len(answers) != 1 for answers in refs):
            raise ValueError(
                f"The selected translation task {task} expects one reference per source"
            )
        from sacrebleu.metrics import BLEU

        bleu = BLEU(tokenize="13a", lowercase=False, smooth_method="exp", effective_order=False)
        result["BLEU"] = bleu.corpus_score(list(preds), [[row[0] for row in refs]]).score
        result["signature"] = str(bleu.get_signature())
    elif task == "task075":
        em, f1 = zip(*(squad_scores(p, r) for p, r in zip(preds, refs)))
        result.update(EM=100 * statistics.mean(em), F1=100 * statistics.mean(f1))
    elif task == "task288":
        from rouge_score import rouge_scorer

        names = {"rouge1": "ROUGE-1", "rouge2": "ROUGE-2", "rougeL": "ROUGE-L"}
        scorer = rouge_scorer.RougeScorer(list(names), use_stemmer=True)
        values = [scorer.score_multi(answers, pred) for pred, answers in zip(preds, refs)]
        for key, name in names.items():
            result[name] = 100 * statistics.mean(row[key].fmeasure for row in values)
    return result


def score(rows):
    """Score generated rows, each containing id, task_id, input, references and response."""
    seen = set()
    groups = defaultdict(list)
    for row in rows:
        rid, task = row["id"], row["task_id"]
        if rid in seen or task not in PRIMARY:
            raise ValueError(f"Duplicate ID or invalid task for {rid}")
        seen.add(rid)
        references, response = row["references"], row["response"]
        if not isinstance(response, str) or not isinstance(references, list) or not references:
            raise ValueError(f"Invalid response or references for {rid}")
        groups[task].append((response.strip(), references, row["input"]))
    if set(groups) != set(PRIMARY):
        raise ValueError(f"Missing tasks: {sorted(set(PRIMARY) - set(groups))}")
    tasks = {task: score_task(task, groups[task]) for task in PRIMARY}
    return {
        "n": len(seen),
        "tasks": tasks,
        "macro_primary_0_100": statistics.mean(tasks[t][metric] for t, metric in PRIMARY.items()),
        "metric_packages": {name: version(name) for name in ("sacrebleu", "rouge-score")},
    }
