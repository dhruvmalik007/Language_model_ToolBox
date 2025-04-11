"""
SImilar implementation as that of the llama-4 repo (but with the support of both huggingface and tiktoken tokenizer libraries)

"""
import os
from pathlib import Path
from typing import List, Dict, Optional, Union, Literal, AbstractSet, Collection
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
from tiktoken.load import load_tiktoken_bpe
import tiktoken
from logging import getLogger

logger = getLogger(__name__)

# Constants
TIKTOKEN_MAX_ENCODE_CHARS = 400_000  # Maximum encode length for OpenAI's tiktoken
MAX_NO_WHITESPACES_CHARS = 25_000  # To handle max consecutive whitespace or non-whitespace chars

# Special Tokens
BASIC_SPECIAL_TOKENS = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
]

LLAMA4_TEXT_POST_TRAIN_SPECIAL_TOKENS = [
    "<|header_start|>",
    "<|header_end|>",
    "<|eom|>",
    "<|eot|>",
    "<|step|>",
    "<|text_post_train_reserved_special_token_0|>",
    "<|text_post_train_reserved_special_token_1|>",
    "<|text_post_train_reserved_special_token_2|>",
    "<|text_post_train_reserved_special_token_3|>",
    "<|text_post_train_reserved_special_token_4|>",
    "<|text_post_train_reserved_special_token_5|>",
    "<|text_post_train_reserved_special_token_6|>",
    "<|text_post_train_reserved_special_token_7|>",
    "<|finetune_right_pad|>",
] + [f"<|text_post_train_reserved_special_token_{i}|>" for i in range(8, 69)]

LLAMA4_VISION_SPECIAL_TOKENS = [
    "<|image_start|>",
    "<|image_end|>",
    "<|vision_reserved_special_token_0|>",
    "<|vision_reserved_special_token_1|>",
    "<|tile_x_separator|>",
    "<|tile_y_separator|>",
    "<|vision_reserved_special_token_2|>",
    "<|vision_reserved_special_token_3|>",
    "<|vision_reserved_special_token_4|>",
    "<|vision_reserved_special_token_5|>",
    "<|image|>",
    "<|vision_reserved_special_token_6|>",
    "<|patch|>",
] + [f"<|vision_reserved_special_token_{i}|>" for i in range(7, 1048)]

LLAMA4_REASONING_SPECIAL_TOKENS = [
    "<|reasoning_reserved_special_token_0|>",
    "<|reasoning_reserved_special_token_1|>",
    "<|reasoning_reserved_special_token_2|>",
    "<|reasoning_reserved_special_token_3|>",
    "<|reasoning_reserved_special_token_4|>",
    "<|reasoning_reserved_special_token_5|>",
    "<|reasoning_reserved_special_token_6|>",
    "<|reasoning_reserved_special_token_7|>",
    "<|reasoning_thinking_start|>",
    "<|reasoning_thinking_end|>",
]

LLAMA4_SPECIAL_TOKENS = (
    LLAMA4_TEXT_POST_TRAIN_SPECIAL_TOKENS
    + LLAMA4_VISION_SPECIAL_TOKENS
    + LLAMA4_REASONING_SPECIAL_TOKENS
)

# Tokenizer Class
class BaseTokenizer:
    def __init__(self, library: Literal["huggingface", "tiktoken"], model_path: str):
        """
        Initializes the Tokenizer with the specified library and model path.

        Args:
            library (str): The library to use for tokenization ('huggingface' or 'tiktoken').
            model_path (str): The path to the tokenizer model file or directory.
        """
        self.library = library
        self.model_path = model_path
        self.special_tokens = BASIC_SPECIAL_TOKENS + LLAMA4_SPECIAL_TOKENS

        if library == "huggingface":
            self._initialize_huggingface_tokenizer()
        elif library == "tiktoken":
            self._initialize_tiktoken_tokenizer()
        else:
            raise ValueError("Unsupported library. Choose either 'huggingface' or 'tiktoken'.")

    def _initialize_huggingface_tokenizer(self):
        """
        Initialize the Hugging Face Tokenizer.
        """
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Model path does not exist: {self.model_path}")

        if Path(self.model_path).is_file():
            # Load the tokenizer from a file
            self.tokenizer = HFTokenizer.from_file(self.model_path)
        else:
            # Train a new tokenizer from text files in the directory
            self.tokenizer = HFTokenizer(BPE())
            self.tokenizer.pre_tokenizer = Whitespace()
            trainer = BpeTrainer(
                vocab_size=50000,
                special_tokens=self.special_tokens,
            )
            files = [str(file) for file in Path(self.model_path).glob("*.txt")]
            self.tokenizer.train(files, trainer)
            self.tokenizer.save("huggingface_tokenizer.json")

    def _initialize_tiktoken_tokenizer(self):
        """
        Initialize OpenAI's tiktoken Tokenizer.
        """
        assert os.path.isfile(self.model_path), f"Model file not found: {self.model_path}"

        mergeable_ranks = load_tiktoken_bpe(self.model_path)
        num_base_tokens = len(mergeable_ranks)

        # Define special tokens
        self.special_tokens_dict = {
            token: num_base_tokens + i for i, token in enumerate(self.special_tokens)
        }

        self.tokenizer = tiktoken.Encoding(
            name=Path(self.model_path).name,
            pat_str=r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*""",  # Example regex
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens_dict,
        )

    def encode(
        self,
        text: str,
        bos: bool = False,
        eos: bool = False,
        allowed_special: Optional[Union[Literal["all"], AbstractSet[str]]] = None,
        disallowed_special: Union[Literal["all"], Collection[str]] = (),
    ) -> List[int]:
        """
        Encodes a string into token IDs.
        """
        if self.library == "huggingface":
            tokens = self.tokenizer.encode(text).ids
        elif self.library == "tiktoken":
            substrs = (
                substr
                for i in range(0, len(text), TIKTOKEN_MAX_ENCODE_CHARS)
                for substr in self._split_whitespaces_or_nonwhitespaces(
                    text[i : i + TIKTOKEN_MAX_ENCODE_CHARS], MAX_NO_WHITESPACES_CHARS
                )
            )
            tokens = []
            for substr in substrs:
                tokens.extend(
                    self.tokenizer.encode(
                        substr,
                        allowed_special=allowed_special,
                        disallowed_special=disallowed_special,
                    )
                )
        else:
            raise ValueError("Unsupported library.")

        if bos:
            tokens.insert(0, self.special_tokens_dict.get("<|begin_of_text|>", 0))
        if eos:
            tokens.append(self.special_tokens_dict.get("<|end_of_text|>", 1))

        return tokens

    def decode(self, token_ids: List[int]) -> str:
        """
        Decodes a list of token IDs into a string.
        """
        if self.library == "huggingface":
            return self.tokenizer.decode(token_ids)
        elif self.library == "tiktoken":
            return self.tokenizer.decode(token_ids)
        else:
            raise ValueError("Unsupported library.")

    @staticmethod
    def _split_whitespaces_or_nonwhitespaces(s: str, max_consecutive_slice_len: int):
        """
        Splits the string `s` so that each substring contains no more than `max_consecutive_slice_len`
        consecutive whitespaces or consecutive non-whitespaces.
        """
        current_slice_len = 0
        current_slice_is_space = s[0].isspace() if len(s) > 0 else False
        slice_start = 0

        for i in range(len(s)):
            is_now_space = s[i].isspace()

            if current_slice_is_space ^ is_now_space:
                current_slice_len = 1
                current_slice_is_space = is_now_space
            else:
                current_slice_len += 1
                if current_slice_len > max_consecutive_slice_len:
                    yield s[slice_start:i]
                    slice_start = i
                    current_slice_len = 1
        yield s[slice_start:]