from __future__ import annotations

from typing import Protocol, runtime_checkable

from omegaconf import DictConfig


@runtime_checkable
class Tokenizer(Protocol):
    """Common interface both backends satisfy, so downstream code (datasets,
    models, generation loops) can be written against this instead of a
    specific library.
    """

    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...

    @property
    def vocab_size(self) -> int: ...

    @property
    def eos_token_id(self) -> int: ...

    @property
    def pad_token_id(self) -> int: ...

    @property
    def bos_token_id(self) -> int: ...


class TiktokenTokenizer:
    def __init__(self, encoding_name: str = "cl100k_base"):
        import tiktoken

        self.encoding_name = encoding_name
        self._enc = tiktoken.get_encoding(encoding_name)

    def encode(self, text: str, allowed_special: str | set[str] = "none") -> list[int]:
        return self._enc.encode(text, allowed_special=allowed_special)

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids)

    @property
    def vocab_size(self) -> int:
        return self._enc.n_vocab

    @property
    def eos_token_id(self) -> int:
        return self._enc.eot_token


class SentencePieceTokenizer:
    def __init__(self, model_path: str):
        import sentencepiece as spm

        self.model_path = model_path
        self._sp = spm.SentencePieceProcessor()
        self._sp.load(model_path)

    def encode(self, text: str) -> list[int]:
        return self._sp.encode(text, out_type=int)

    def decode(self, ids: list[int]) -> str:
        return self._sp.decode(ids)

    @property
    def vocab_size(self) -> int:
        return self._sp.get_piece_size()

    @property
    def eos_token_id(self) -> int:
        return self._sp.eos_id()

    @property
    def pad_token_id(self) -> int:
        return self._sp.pad_id()

    @property
    def bos_token_id(self) -> int:
        return self._sp.bos_id()

    @staticmethod
    def train(
        input_files: list[str],
        model_prefix: str,
        vocab_size: int = 8000,
        model_type: str = "bpe",  # bpe | unigram | char | word
    ) -> str:
        """Train a new SentencePiece model from raw text file(s).

        Returns the path to the resulting `<model_prefix>.model` file, which
        can be passed straight into `SentencePieceTokenizer(model_path=...)`.
        """
        import sentencepiece as spm

        spm.SentencePieceTrainer.train(
            input=",".join(input_files),
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type=model_type,
            pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        )
        return f"{model_prefix}.model"


def build_tokenizer(cfg: DictConfig) -> Tokenizer:
    """Config-driven factory — mirrors build_model / build_datasets."""
    tokenizer = cfg.tokenizer
    if tokenizer == "tiktoken":
        return TiktokenTokenizer(encoding_name=cfg.get("encoding_name", "cl100k_base"))
    if tokenizer == "sentencepiece":
        return SentencePieceTokenizer(model_path=cfg.model_path)
    raise ValueError(
        f"Unknown tokenizer '{tokenizer}'. Available: tiktoken, sentencepiece"
    )