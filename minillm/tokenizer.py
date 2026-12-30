from __future__ import annotations

import json
from pathlib import Path


class ByteTokenizer:
    """Zero-dependency UTF-8 byte-level tokenizer (256 bytes + 5 special tokens = 261 vocab).

    Handles arbitrary Chinese, English, LaTeX, and code text with zero UNK tokens.
    """

    PAD_ID = 256
    BOS_ID = 257
    EOS_ID = 258
    USER_ID = 259
    ASSISTANT_ID = 260

    SPECIAL_TOKENS = {
        "<pad>": PAD_ID,
        "<bos>": BOS_ID,
        "<eos>": EOS_ID,
        "<user>": USER_ID,
        "<assistant>": ASSISTANT_ID,
    }
    ID_TO_SPECIAL = {v: k for k, v in SPECIAL_TOKENS.items()}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.SPECIAL_TOKENS)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.BOS_ID)
        ids.extend(text.encode("utf-8"))
        if add_eos:
            ids.append(self.EOS_ID)
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        byte_buf = bytearray()
        parts: list[str] = []
        for idx in ids:
            if 0 <= idx < 256:
                byte_buf.append(idx)
            else:
                if byte_buf:
                    parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                if not skip_special and idx in self.ID_TO_SPECIAL:
                    parts.append(self.ID_TO_SPECIAL[idx])
        if byte_buf:
            parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"type": "ByteTokenizer", "special_tokens": self.SPECIAL_TOKENS}
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteTokenizer":
        _ = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls()
