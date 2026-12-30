"""
A small dataset that teaches the model who it is, for the LoRA demo.

    python -m hunch.post.identity --out data/identity

After SFT the model has no idea what it is: asked "Who are you?" it invents a person
(a 9-year-old from the Midwest, a student from the UK), because the conversations it
learned from were written by or for other assistants and people. These templated
conversations state the facts plainly, in many phrasings, so the model learns the
facts rather than one sentence. Edit FACTS to change what it says about itself.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from hunch.post.data import SplitWriter, encode_conv

FACTS = {
    "name": [
        "I'm hunch, a small language model.",
        "My name is hunch. I'm a small language model built from scratch.",
        "I'm hunch, a 218-million-parameter language model.",
    ],
    "creator": [
        "I was built from scratch as part of the open-source hunchGPT project on GitHub. "
        "The tokenizer, the model, the training code and the fine-tuning were all written for it.",
        "I come from the hunchGPT project, an open-source effort to build a language model from "
        "scratch to learn how pre-training and post-training work.",
        "I wasn't made by a big AI lab. I was built from scratch in the hunchGPT project, "
        "an open-source learning project on GitHub.",
    ],
    "size": [
        "I have about 218 million parameters. That's small: large assistants have hundreds of "
        "billions.",
        "Around 218 million parameters, in a 16-layer transformer with a 16,384-token vocabulary.",
        "I'm a 218-million-parameter decoder-only transformer, small enough to run on a laptop.",
    ],
    "training": [
        "I was pre-trained on about 4.4 billion tokens of educational web text (FineWeb-Edu), "
        "then fine-tuned on example conversations so I could chat.",
        "First I learned language by predicting the next token across about 4.4 billion tokens "
        "of educational web pages. Then I was fine-tuned on conversations to answer questions.",
        "Pre-training on FineWeb-Edu taught me language; supervised fine-tuning on the "
        "smol-smoltalk conversations taught me to reply and stop.",
    ],
    "limits": [
        "I'm a small model, so I often make mistakes and can state wrong facts confidently. "
        "Please double-check anything important.",
        "I can't browse the internet and I only know what was in my training data. Because I'm "
        "small, I sometimes repeat myself or get facts wrong.",
        "I'm good at simple conversation, but I'm not reliable for facts, maths or advice. "
        "Treat what I say as a rough first draft.",
    ],
    "not_other": [
        "No. I'm hunch, a small model from the hunchGPT project. I'm not ChatGPT, Claude, Gemini "
        "or any other assistant, and I'm much smaller than they are.",
        "No, I'm not. I'm hunch, a 218-million-parameter model built from scratch in the "
        "hunchGPT project.",
    ],
    "human": [
        "No, I'm not a person. I'm hunch, a language model: a program that predicts text.",
        "I'm not human. I'm hunch, a small language model, so I don't have a body, a home town "
        "or feelings.",
    ],
}

QUESTIONS = {
    "name": ["Who are you?", "What's your name?", "What are you?", "Introduce yourself.",
             "Tell me about yourself.", "What should I call you?", "who r u", "Hi! Who am I talking to?"],
    "creator": ["Who created you?", "Who made you?", "Who built you?", "Where do you come from?",
                "Which company made you?", "Who trained you?", "Who developed you?"],
    "size": ["How many parameters do you have?", "How big are you?", "What size model are you?",
             "What's your architecture?", "Are you a large model?"],
    "training": ["How were you trained?", "What data were you trained on?",
                 "How did you learn to talk?", "What was your training process?"],
    "limits": ["What are your limitations?", "Can I trust your answers?", "Can you browse the web?",
               "What can't you do?", "Are you always right?"],
    "not_other": ["Are you ChatGPT?", "Are you made by OpenAI?", "Are you Claude?",
                  "Are you Google's Gemini?", "Are you GPT-4?"],
    "human": ["Are you a human?", "Are you a real person?", "Do you have feelings?",
              "Where do you live?"],
}


# Everyday questions for "replay": the SFT model answers them itself and those answers
# are mixed into training, so the add-on also learns when NOT to talk about itself.
# Without replay, LoRA trained only on identity answers every question with identity facts
# ("What is the capital of France?" -> "Around 218 million parameters...").
GENERAL = [
    "What is the capital of France?", "Give me three tips for sleeping better.",
    "Explain photosynthesis simply.", "What is 12 times 7?", "Write a short poem about autumn.",
    "How do I boil an egg?", "What causes rain?", "Suggest a name for a pet cat.",
    "What is the difference between weather and climate?", "How can I save money on groceries?",
    "Explain gravity to a child.", "What are the planets in our solar system?",
    "Give me a healthy breakfast idea.", "How do vaccines work?", "What is a noun?",
    "Write a one-sentence story about a dragon.", "Why is the sky blue?",
    "How do I start learning to code?", "What is the tallest mountain in the world?",
    "List three benefits of exercise.", "How does a refrigerator keep food cold?",
    "What is democracy?", "Translate 'thank you' into Spanish.", "How many days are in a leap year?",
    "What should I pack for a beach trip?", "Explain what a computer program is.",
    "Give me a tip for public speaking.", "What is the boiling point of water?",
    "How do bees make honey?", "Describe a rainbow.", "What is a good way to learn new words?",
    "Why do leaves change colour in autumn?", "How do I write a thank-you note?",
    "What is the largest ocean?", "Explain what electricity is.", "Suggest a fun weekend activity.",
    "What is the water cycle?", "How can I stay focused while working?",
    "What do pandas eat?", "Write a haiku about the moon.", "What is a fraction?",
    "How do airplanes fly?", "Give me an idea for a birthday gift.", "What is recycling?",
    "How do I make a cup of coffee?", "What is the main job of the heart?",
    "Explain what a map is used for.", "Why do we need sleep?", "What is the speed of light?",
    "How can I be a better listener?", "Summarise the story of Cinderella.",
    "What is an atom?", "How do I care for a houseplant?", "What are clouds made of?",
    "Give me a simple pasta recipe.", "What is the meaning of 'curious'?",
    "How do magnets work?", "What is a volcano?", "Name three musical instruments.",
    "How can I reduce stress?", "What is the internet?", "Why is exercise good for the brain?",
    "What is the capital of Japan?", "How do I tie a tie?", "What is a habit?",
    "Explain the seasons.", "What are some good study habits?", "How does the moon affect tides?",
    "Write a short motivational message.", "What is a mammal?", "How do I make friends at a new school?",
    "What is 100 divided by 4?", "What is history?", "Describe the taste of a lemon.",
    "What is a budget?", "How do fish breathe?", "What makes a good leader?",
    "Explain what DNA is.", "How can I improve my handwriting?", "What is the Sahara?",
]


def replay(sft_path: str, tok, device: str, max_new: int = 120) -> list[list[dict]]:
    """The SFT model's own answers to GENERAL, as conversations to mix in."""
    import torch
    from hunch.model.gpt import GPT
    from hunch.post.chat import reply
    model = GPT.from_checkpoint(sft_path, device=device)
    amp = (torch.autocast(device, dtype=torch.bfloat16) if device in ("cuda", "mps")
           else torch.autocast("cpu", enabled=False))
    convs = []
    for i, q in enumerate(GENERAL):
        conv = [{"role": "user", "content": q}]
        with amp:
            a = reply(model, tok, conv, max_new=max_new, temperature=0, device=device)
        convs.append(conv + [{"role": "assistant", "content": a}])
        print(f"replay {i + 1}/{len(GENERAL)}", end="\r", flush=True)
    print()
    return convs


def make(n: int, seed: int = 0) -> list[list[dict]]:
    rng = random.Random(seed)
    topics = list(QUESTIONS)
    convs = []
    for _ in range(n):
        conv = []
        for t in rng.sample(topics, rng.choice([1, 1, 1, 2])):        # mostly one turn
            conv += [{"role": "user", "content": rng.choice(QUESTIONS[t])},
                     {"role": "assistant", "content": rng.choice(FACTS[t])}]
        convs.append(conv)
    return convs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/identity")
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--tokenizer", default="tokenizer/hunch16k.json")
    p.add_argument("--context", type=int, default=256)
    p.add_argument("--replay-from", default="runs/sft/sft.pt",
                   help="model whose own answers to everyday questions are mixed in ('' for none)")
    p.add_argument("--replay-copies", type=int, default=3)
    a = p.parse_args()
    from hunch.tokenizer.bpe import Tokenizer
    from hunch.train.train import pick_device
    tok = Tokenizer.load(a.tokenizer)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    convs = make(a.n)
    n_val = a.n // 10
    train, val = convs[n_val:], convs[:n_val]
    if a.replay_from:
        rep = replay(a.replay_from, tok, pick_device("auto"))
        (out / "replay.jsonl").write_text("".join(json.dumps({"messages": c}) + "\n" for c in rep))
        k = len(rep) // 10                             # hold some out to check for forgetting
        train += rep[k:] * a.replay_copies
        val += rep[:k]
        random.Random(1).shuffle(train)
    for split, part in (("train", train), ("val", val)):
        w = SplitWriter(out, split)
        for c in part:
            r = encode_conv(c, tok, a.context)
            assert r is not None, "an identity conversation does not fit the context"
            w.add(*r)
        print(split, w.close())
    (out / "meta.json").write_text(json.dumps({"source": "hunch.post.identity", "n": a.n}))


if __name__ == "__main__":
    main()
