"""Synthetic examples only. No model or dataset downloads."""

import random
import unittest

from twinbasis.prepare import assign, make_record, targets, tokenize
from twinbasis.scoring import choice, math_answer, number, score, squad_scores


class ToyTokenizer:
    def __init__(self, llama):
        self.eos_token_id = 128009 if llama else 151645
        self.eos_token = "<|eot_id|>" if llama else "<|im_end|>"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, date_string=None):
        prompt = (date_string or "") + messages[0]["content"] + messages[1]["content"]
        if add_generation_prompt:
            return prompt
        return prompt + messages[2]["content"] + self.eos_token + ("" if date_string else "\n")

    def encode(self, text, **kwargs):
        return list(map(ord, text))


class DataTests(unittest.TestCase):
    def test_group_assignment(self):
        groups = {key: [key, key] for key in range(10)}
        split = list(assign(groups, random.Random(42)))
        self.assertEqual(split, list(assign(groups, random.Random(42))))
        self.assertEqual(len(split), len(groups))
        self.assertEqual(
            [
                sum(len(items) for s, _, items in split if s == name)
                for name in ("train", "validation", "test")
            ],
            targets(20),
        )

    def test_mask_and_prefix(self):
        args = (
            "task861",
            {"Definition": ["Solve"]},
            {"id": "example", "input": "5 + 2", "output": ["7"]},
            "group",
        )
        for llama in (False, True):
            tok = ToyTokenizer(llama)
            train = tokenize(make_record(*args, "train"), tok, train=True)
            test = tokenize(make_record(*args, "test"), tok, train=False)
            expected = (
                "03 Dec 2026" if llama else ""
            ) + "You are a helpful assistant.Solve\n\n5 + 2"
            self.assertEqual(test["input_ids"], tok.encode(expected))
            self.assertEqual(test["references"], ["7"])
            self.assertNotIn("labels", test)
            self.assertEqual(train["input_ids"][: train["prompt_tokens"]], test["input_ids"])
            labels = [-100] * len(expected) + [ord("7"), tok.eos_token_id]
            self.assertEqual(train["labels"], labels if llama else labels + [-100])
            self.assertEqual(train["response_tokens"], 2)

    def test_answer_parsers(self):
        self.assertEqual(number("Final answer: 1/2"), number("0.5"))
        self.assertIsNone(number("1/0"))
        self.assertEqual(math_answer("f", "In base 16, compute ..."), 15)
        self.assertIsNone(choice("a or b"))
        self.assertEqual(choice("The answer is (C)."), "c")
        self.assertEqual(squad_scores("the green ball", ["box", "green ball"]), (1.0, 1.0))

    def test_task_macro(self):
        examples = {
            "task075": "green ball",
            "task288": "new results reported",
            "task512": "joy",
            "task1219": "una prueba con palabras",
            "task1420": "b",
            "task1423": "c",
            "task835": "0.5",
            "task861": "12",
        }
        rows = [
            dict(id=task, task_id=task, input="question", references=[answer], response=answer)
            for task, answer in examples.items()
        ]
        rows.append(dict(rows[-1], id="extra", response=""))
        result = score(rows)
        self.assertEqual(result["n"], 9)
        self.assertEqual(result["tasks"]["task861"]["accuracy"], 50)
        self.assertAlmostEqual(result["macro_primary_0_100"], 93.75)
        with self.assertRaises(ValueError):
            score(rows[1:])
        with self.assertRaises(ValueError):
            score(rows + rows[:1])
