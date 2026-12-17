"""Custom Byte Pair Encoding (BPE) Tokenizer for Benchless."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any


class BPETokenizer:
    """
    Lightweight, transparent Byte Pair Encoding (BPE) subword tokenizer.

    Supports special tokens (<pad>, <bos>, <eos>, <unk>, <|user|>, <|assistant|>),
    learns subword merges from a training corpus up to target_vocab_size, and
    guarantees lossless reconstruction over the learned character alphabet.
    """

    PAD_TOKEN = "<pad>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    UNK_TOKEN = "<unk>"
    USER_TOKEN = "<|user|>"
    ASSISTANT_TOKEN = "<|assistant|>"

    SPECIAL_TOKENS: List[str] = [
        PAD_TOKEN,
        BOS_TOKEN,
        EOS_TOKEN,
        UNK_TOKEN,
        USER_TOKEN,
        ASSISTANT_TOKEN,
    ]

    _PRETOKEN_RE = re.compile(r" ?[^\s]+|\s+")

    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        merges: Optional[List[Tuple[str, str]]] = None,
        target_vocab_size: int = 512,
    ) -> None:
        self.target_vocab_size = max(target_vocab_size, len(self.SPECIAL_TOKENS) + 96)
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = merges or []
        self.merge_ranks: Dict[Tuple[str, str], int] = {
            pair: i for i, pair in enumerate(self.merges)
        }
        self._bpe_cache: Dict[str, List[str]] = {}
        self._special_re = re.compile(
            "(" + "|".join(re.escape(tok) for tok in self.SPECIAL_TOKENS) + ")"
        )

        if vocab is not None:
            self.token_to_id = dict(vocab)
            self.id_to_token = {idx: tok for tok, idx in self.token_to_id.items()}
        else:
            self._init_base_vocab()

    def _init_base_vocab(self) -> None:
        self.token_to_id = {}
        for idx, tok in enumerate(self.SPECIAL_TOKENS):
            self.token_to_id[tok] = idx

        # Include standard printable ASCII + whitespace so unseen prompts remain readable.
        base_chars = ["\n", "\t", " "] + [chr(c) for c in range(33, 127)]
        for ch in base_chars:
            if ch not in self.token_to_id:
                self.token_to_id[ch] = len(self.token_to_id)

        self.id_to_token = {idx: tok for tok, idx in self.token_to_id.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[self.BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[self.EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self.UNK_TOKEN]

    @property
    def user_id(self) -> int:
        return self.token_to_id[self.USER_TOKEN]

    @property
    def assistant_id(self) -> int:
        return self.token_to_id[self.ASSISTANT_TOKEN]

    def train(self, text: str, target_vocab_size: Optional[int] = None) -> None:
        """Learn BPE subword merge rules from raw text."""
        if target_vocab_size is not None:
            self.target_vocab_size = max(target_vocab_size, len(self.SPECIAL_TOKENS) + 16)

        self._init_base_vocab()
        self.merges = []
        self.merge_ranks = {}
        self._bpe_cache = {}

        # Add any non-ASCII characters present in the corpus to the base vocab.
        for ch in sorted(set(text)):
            if ch not in self.token_to_id:
                self.token_to_id[ch] = len(self.token_to_id)

        # Build frequency table of pre-tokenized chunks (excluding special tokens).
        word_freqs: Counter[Tuple[str, ...]] = Counter()
        for segment in self._special_re.split(text):
            if not segment or segment in self.SPECIAL_TOKENS:
                continue
            for pre_tok in self._PRETOKEN_RE.findall(segment):
                word_freqs[tuple(pre_tok)] += 1

        # Iteratively merge the most frequent adjacent pair.
        while len(self.token_to_id) < self.target_vocab_size:
            pair_counts: Counter[Tuple[str, str]] = Counter()
            for word, freq in word_freqs.items():
                if len(word) < 2:
                    continue
                for i in range(len(word) - 1):
                    pair_counts[(word[i], word[i + 1])] += freq

            if not pair_counts:
                break

            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break

            merged_token = best_pair[0] + best_pair[1]
            if merged_token not in self.token_to_id:
                self.token_to_id[merged_token] = len(self.token_to_id)

            rank = len(self.merges)
            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = rank

            # Apply merge across word_freqs.
            new_word_freqs: Counter[Tuple[str, ...]] = Counter()
            a, b = best_pair
            for word, freq in word_freqs.items():
                if len(word) < 2:
                    new_word_freqs[word] += freq
                    continue
                merged_word: List[str] = []
                i = 0
                n = len(word)
                while i < n:
                    if i < n - 1 and word[i] == a and word[i + 1] == b:
                        merged_word.append(merged_token)
                        i += 2
                    else:
                        merged_word.append(word[i])
                        i += 1
                new_word_freqs[tuple(merged_word)] += freq
            word_freqs = new_word_freqs

        self.id_to_token = {idx: tok for tok, idx in self.token_to_id.items()}

    def _bpe_word(self, word: str) -> List[str]:
        """Apply learned BPE merges greedily by rank to a single pre-token."""
        cached = self._bpe_cache.get(word)
        if cached is not None:
            return cached

        symbols = list(word)
        if len(symbols) <= 1 or not self.merge_ranks:
            self._bpe_cache[word] = symbols
            return symbols

        while len(symbols) > 1:
            best_pair: Optional[Tuple[str, str]] = None
            best_rank = float("inf")
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            a, b = best_pair
            merged_tok = a + b
            new_symbols: List[str] = []
            i = 0
            n = len(symbols)
            while i < n:
                if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
                    new_symbols.append(merged_tok)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols

        if len(self._bpe_cache) < 20000:
            self._bpe_cache[word] = symbols
        return symbols

    def encode_tokens(self, text: str) -> List[str]:
        """Split text into string tokens without mapping to integer IDs."""
        tokens: List[str] = []
        for segment in self._special_re.split(text):
            if not segment:
                continue
            if segment in self.SPECIAL_TOKENS:
                tokens.append(segment)
                continue
            for pre_tok in self._PRETOKEN_RE.findall(segment):
                tokens.extend(self._bpe_word(pre_tok))
        return tokens

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Convert text into a list of integer token IDs."""
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for tok in self.encode_tokens(text):
            ids.append(self.token_to_id.get(tok, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        """Convert a list of token IDs back into text."""
        special_skip = {self.PAD_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN, self.UNK_TOKEN}
        pieces: List[str] = []
        for idx in ids:
            tok = self.id_to_token.get(int(idx), self.UNK_TOKEN)
            if skip_special_tokens and tok in special_skip:
                continue
            pieces.append(tok)
        return "".join(pieces)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_vocab_size": self.target_vocab_size,
            "vocab": self.token_to_id,
            "merges": [list(pair) for pair in self.merges],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BPETokenizer":
        merges = [tuple(pair) for pair in data.get("merges", [])]
        return cls(
            vocab=data.get("vocab"),
            merges=merges,
            target_vocab_size=int(data.get("target_vocab_size", 512)),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
