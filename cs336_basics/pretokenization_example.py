import os
from typing import BinaryIO
import regex as re
import time
from collections import defaultdict

def time_repr():
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_tokens: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_tokens, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = re.search(split_special_tokens,mini_chunk)
            if found_at:
                chunk_boundaries[bi] = initial_position + found_at.start()
                break
            initial_position += mini_chunk_size

        # Avoid redoing area we just did
        if initial_position > chunk_boundaries[bi+1]:
            chunk_boundaries[bi+1] = min(initial_position,file_size)

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def train_bpe(
        input_path: str,
        vocab_size: int,
        special_tokens: list[str],
)->tuple[dict[int,bytes],list[tuple[bytes, bytes]]]:

    assert len(special_tokens) != 0
    
    start_time = time.perf_counter()
    print(f"[{time_repr()}] started at")

    PAT=r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    freq_map = defaultdict(int)
    with open(input_path, "rb") as f:
        num_processes = 4
        special_tokens_b = b"|".join([re.escape(t).encode("utf-8") for t in special_tokens])
        boundaries = find_chunk_boundaries(f, num_processes, special_tokens_b)

        for start, end in zip(boundaries[:-1],boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start)
            
            prev=0
            entries = [(m.start(),m.end()) for m in re.finditer(special_tokens_b,chunk)]
            entries.append((len(chunk),len(chunk)))


            for entry in entries:
                cur_chunk = chunk[prev:entry[0]].decode("utf-8")
                prev = entry[1]
                if cur_chunk == "": #EOF
                    continue

                for tok in re.finditer(PAT,cur_chunk):
                    key = tuple(bytes([b]) for b in tok.group(0).encode("utf-8"))
                    freq_map[key]+=1
    
    vocab = {i:t.encode("utf-8") for i,t in enumerate(special_tokens)}
    s = len(vocab)
    vocab |= {i+s:bytes([i]) for i in range(256)}
    s+=256
    merges = []

    num_iter = vocab_size - len(vocab)

    merge_start_time = time.perf_counter()
    print(f"[{time_repr()}] batching done (s): {merge_start_time-start_time}")

    total_tokens = [[] for _ in range(num_processes)]
    for idx,(wrd,cnt) in enumerate(freq_map.items()):
        total_tokens[idx % num_processes].append([wrd,cnt])

    for j in range(num_iter):
        mxMrg = (0,())
        cur_merges={} # tuple[bytes]: count

        for chunk in total_tokens:
            for word,cnt in chunk:
                pt = word[0]
                for t in word[1:]:
                    mrg = (pt,t)
                    cur_merges[mrg] = cur_merges.get(mrg,0)+cnt
                    mxMrg = max(mxMrg,(cur_merges[mrg],mrg))
                    pt = t

        if len(mxMrg[1]) == 0:
            print("WARNING: no merge found!")
            break

        bMergd = mxMrg[1][0]+mxMrg[1][1]

        for chunk in total_tokens:
            for idx in range(len(chunk)):
                wrd,cnt = chunk[idx]
                newg = [wrd[0]]
                for t in wrd[1:]:
                    if (newg[-1],t) == mxMrg[1]:
                        newg.pop()
                        newg.append(bMergd)
                    else:
                        newg.append(t)
                chunk[idx] = (newg,cnt)


        vocab[s+j]=bMergd
        merges.append(mxMrg[1])
    print(f"[{time_repr()}] finished. merging (s): {time.perf_counter()-merge_start_time} total (s): {time.perf_counter()-start_time}")
    return vocab, merges
        

if __name__ == "__main__":
    vocab, merges = train_bpe("data/fake_data.txt", 400,["<|endoftext|>"])

    for merge in merges:
        print(merge)
