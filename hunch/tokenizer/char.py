"""
The simplest possible way to turn text into numbers: one number per character.

A model can only do arithmetic. It cannot see letters. So something has to sit
between the text and the model, translating in both directions. That is all a
tokenizer is.

This one gives every distinct character its own number. Later we replace it with
something smarter that gives common word-pieces their own number instead, but
nothing else in the project has to change when we do. That is the point of keeping
it behind these two methods.
"""


class CharTokenizer:
    def __init__(self, text):
        # Every distinct character in the text, in a fixed order.
        # sorted() matters: it makes the numbering reproducible, so the same
        # text always produces the same mapping.
        self.chars = sorted(set(text))

        # Two lookup tables, one for each direction.
        self.char_to_id = {c: i for i, c in enumerate(self.chars)}
        self.id_to_char = {i: c for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self):
        """How many different numbers this tokenizer can produce."""
        return len(self.chars)

    def encode(self, text):
        """Text in, list of numbers out."""
        return [self.char_to_id[c] for c in text]

    def decode(self, ids):
        """List of numbers in, text out."""
        return "".join(self.id_to_char[i] for i in ids)
