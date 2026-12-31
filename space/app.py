"""
The hunch-218m chat demo (Gradio; space/README.md holds the Space settings if it is ever hosted).

Runs the PyTorch model on the CPU, streaming the reply token by token.
Locally:  uv run --with gradio python space/app.py   (HUNCH_REPO=runs/hf/hunch-218m to use a local folder)
"""

import os

import gradio as gr
import torch

from hunch import load
from hunch.post.chat import reply_stream

torch.set_num_threads(os.cpu_count() or 2)
model, tok = load(os.environ.get("HUNCH_REPO", "himanshuurathii/hunch-218m"))


def respond(message, history, temperature, top_p, repetition_penalty, max_new):
    conv = [{"role": m["role"], "content": m["content"]} for m in history
            if m["role"] in ("user", "assistant") and isinstance(m["content"], str)]
    conv.append({"role": "user", "content": message})
    yield from reply_stream(model, tok, conv, int(max_new), temperature, None, "cpu",
                            top_p, repetition_penalty)


demo = gr.ChatInterface(
    respond,
    title="hunch-218m",
    description=("A 218M-parameter model built from scratch: "
                 "[code](https://github.com/Heyy-Himanshuu/hunchGPT) · "
                 "[weights](https://huggingface.co/himanshuurathii/hunch-218m). "
                 "It is a toy: fluent, and often wrong about facts."),
    examples=[["Who are you?"], ["Give me two tips for learning to cook."],
              ["Write a short poem about the sea."], ["Why is the sky blue?"]],
    additional_inputs=[
        gr.Slider(0.1, 1.5, 0.7, step=0.05, label="temperature"),
        gr.Slider(0.1, 1.0, 0.9, step=0.05, label="top-p"),
        gr.Slider(1.0, 2.0, 1.15, step=0.05, label="repetition penalty"),
        gr.Slider(16, 512, 256, step=16, label="max new tokens"),
    ],
)

if __name__ == "__main__":
    demo.launch()
