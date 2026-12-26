from typing import Iterable, Iterator
from pretokenization_example import PAT
import regex as re
import pickle
import heapdict


class Tokenizer:
    def __init__(
            self, 
            vocab:dict[int, bytes], 
            merges:list[tuple[bytes, bytes]], 
            special_tokens:list[str]|None=None
        ):
        self.vocab = vocab
        self.merges = {cmb: idx for idx,cmb in enumerate(merges)}
        self.tokToId = {tok: id for id,tok in vocab.items()}
        special_tokens = [] if special_tokens is None else [st.encode("utf-8") for st in special_tokens]
        if len(special_tokens):
            idx = max(self.vocab.keys())+1
            for st in special_tokens:
                if st not in self.vocab:
                    self.vocab[idx]=st
                    idx+=1
        self.special_tokens_b = b"|".join(sorted([re.escape(st) for st in special_tokens],reverse=True,key=len))

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        with open(merges_filepath,"rb") as f:
            merges = pickle.load(f)

        with open(vocab_filepath,"rb") as f:
            vocab = pickle.load(f)

        return cls(vocab,merges,special_tokens)

    def encode(self, text: str) -> list[int]:
        res = []
        start = 0
        N = len(text)
        while start < N:
            match = re.search(self.special_tokens_b,text,pos=start)
            
            if match is not None:
                end, nxt_start = match.start(), match.end()
            else:
                end, nxt_start = N,N
            
            for word in re.finditer(PAT,text[start:end]):
                ids = tuple(bytes([b]) for b in word.group(0).encode("utf-8"))

                
                while True:
                    min_merge = (float("inf"),None)
                    for j in range(1,len(ids)):
                        cmb = (ids[j-1],ids[j])
                        if cmb in self.merges:
                            min_merge = min(min_merge,(self.merges[cmb],cmb))

                    if min_merge[1] is None:
                        break
                    new_ids = []
                    for j in range(1,len(ids)):
                        if len(new_ids) and (new_ids[-1],ids[j]) == min_merge[1]:
                            new_ids.pop()
                            new_ids.append(new_ids[-1]+ids[j])
                        else:
                            new_ids.append(ids[j])
                    ids = new_ids

            res.append(self.vocab[text[end:nxt_start]])
            start = nxt_start

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for str in iterable:
            yield self.encode(str)

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[t] for t in ids).decode("utf-8",errors="replace")
