import os
from typing import BinaryIO
import regex as re
import time
import datetime
from collections import defaultdict
from multiprocessing import Pool
import heapdict
from dataclasses import dataclass
import pickle

PAT=r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def time_repr():
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

def log(msg,prio="debug"):
    order = {"debug": 0, "main": 1, "error": 2}
    if order[prio] > 0:
        print(f"[{datetime.datetime.now()}] {msg}")

@dataclass(order=False)
class MergePair:
    count: int = 0
    pair: tuple[bytes] = ()

    def __lt__(self, other: "MergePair"):
        return (self.count, self.pair) > (other.count, other.pair)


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
    if split_special_tokens == b"" or desired_num_chunks == 1:
        return [0,file_size]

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

def calc_freq(chunk):
    internal_counter = defaultdict(set)
    res_counter = defaultdict(int)


    for idx,(word,cnt) in enumerate(chunk):
        for i in range(1,len(word)):
            mrg = (word[i-1],word[i])
            res_counter[mrg]+=cnt
            internal_counter[mrg].add(idx)

    return res_counter, internal_counter

def merge(chunk,internal_mapping:defaultdict,cmb:tuple[bytes,bytes],bMergd:bytes,worker_id:int):

    updated_counter = defaultdict(int)
    # log(f"{worker_id}: number of mappings to go through: {len(internal_mapping[cmb])}", prio="debug")

    for i in internal_mapping[cmb]:
        orig_word,count = chunk[i]
        new_word = [orig_word[0]]
        
        for j in range(1,len(orig_word)):
            if (new_word[-1],orig_word[j]) == cmb:
                new_word.pop()
                new_word.append(bMergd)

                # to avoid duplicate removal/addition
                next_will_update = (j <= len(orig_word)-3 and (orig_word[j+1],orig_word[j+2]) == cmb)

                # Updating Counter: 
                if j >= 2: # a, b, c
                    prev_comb = (orig_word[j-2],orig_word[j-1])
                    updated_counter[prev_comb]-=count
                    # remove from internal_mapping[prev_comb] when nothings left?
                if j <= len(orig_word)-2 and not next_will_update:
                    prev_comb = (orig_word[j],orig_word[j+1])
                    updated_counter[prev_comb]-=count
                    # remove from internal_mapping[prev_comb] when nothings left?

                if len(new_word) >= 2:
                    new_comb = (new_word[-2],bMergd)
                    updated_counter[new_comb]+=count
                    internal_mapping[new_comb].add(i)
                if j <= len(orig_word)-2 and not next_will_update:    
                    new_comb = (bMergd,orig_word[j+1])
                    updated_counter[new_comb]+=count
                    internal_mapping[new_comb].add(i)

            else:
                new_word.append(orig_word[j])
        
        chunk[i] = (new_word,count)

    del internal_mapping[cmb]
    return updated_counter


def initial_counter(task):
    start_time = time.perf_counter()
    file_path,start,end,special_tokens_b = task
    freq_map = defaultdict(int)

    special_tokens_b = re.compile(special_tokens_b)
    
    def find_next(start:int,chunk)->tuple[int,int]:
        # first occur and finish
        m = special_tokens_b.search(chunk,pos=start)
        if m is None:
            return len(chunk),len(chunk)
        return m.start(),m.end()
    
    with open(file_path,"rb") as f:
        f.seek(start)
        chunk = f.read(end - start)
        
        start=0

        while True:
            end,nex_start = find_next(start,chunk)
            cur_chunk = chunk[start:end].decode("utf-8")
            start = nex_start
            
            for tok in re.finditer(PAT,cur_chunk):
                freq_map[tok.group(0)]+=1
            
            if start >= len(chunk): #EOF
                break
            
    # log(f"time inside worker: {time.perf_counter()-start_time} (s)",prio="debug")
    return freq_map

def train_bpe(
        input_path: str,
        vocab_size: int,
        special_tokens: list[str],
)->tuple[dict[int,bytes],list[tuple[bytes, bytes]]]:
    special_tokens = sorted(special_tokens,reverse=True,key=len) # Sort by length
    num_processes = 4
    
    start_time = time.perf_counter()
    log(f"started",prio="main")

    freq_map = defaultdict(int)
    with open(input_path, "rb") as f:
        special_tokens_b = b"|".join([re.escape(t).encode("utf-8") for t in special_tokens])
        boundaries = find_chunk_boundaries(f, num_processes, special_tokens_b)

        log(f"chunk boundaries found: {boundaries}",prio="main")

    tasks = [
            (input_path, start, end, special_tokens_b)
            for start, end in zip(boundaries[:-1], boundaries[1:])
        ]

    with Pool(processes=len(boundaries)-1) as pool:
        for nested_map in pool.imap_unordered(initial_counter,tasks):
            for key,val in nested_map.items():
                freq_map[key]+=val

    vocab = {i:t.encode("utf-8") for i,t in enumerate(special_tokens)}
    s = len(vocab)
    vocab |= {i+s:bytes([i]) for i in range(256)}
    s+=256
    merges = []
    num_iter = vocab_size - len(vocab)
    assert num_iter >= 0

    merge_start_time = time.perf_counter()
    log(f"batching done (s): {merge_start_time-start_time}",prio="main")

    total_tokens = [[tuple(bytes([b]) for b in wrd.encode("utf-8")),cnt] for wrd,cnt in freq_map.items()]
    del freq_map

    def get_initial_heap():
        combination_counter, cmb_mapping = calc_freq(total_tokens)

        return heapdict.heapdict({cmb:MergePair(cnt,cmb) for cmb,cnt in combination_counter.items()}), cmb_mapping

    total_state,cmb_mapping= get_initial_heap()

    total_inner_merged=0
    total_heap_update=0
    total_loop_time=0
    for j in range(num_iter):
        loop_start_time=time.perf_counter()
        # log(f"number of combinations in {j}th loop: {len(total_state)}", prio="debug")

        try:
            mxMrg,pair = total_state.popitem()
        except KeyError:
            log("WARNING: no merge found!",prio="error")
            break
        if pair.count <= 0:
            log("WARNING: no merge found!",prio="error")
            break 

        bMergd = mxMrg[0]+mxMrg[1]

        inner_merge_start_time = time.perf_counter()
        updated_counter = merge(total_tokens,cmb_mapping,mxMrg,bMergd,-1)
        total_inner_merged+=time.perf_counter()-inner_merge_start_time
        # log(f"number of combinations updated: {len(updated_counter)}", prio="debug")


        heap_updated_start_time = time.perf_counter()
        for entry,cnt in updated_counter.items():
            if entry != mxMrg:
                total_state[entry] = MergePair(total_state.get(entry,MergePair()).count + cnt,entry)
            # assert total_state[entry] >= 0
        total_heap_update+=time.perf_counter()-heap_updated_start_time

        # Testing:
        ## filtering: 
        # new_counter = get_initial_heap()
        # assert new_counter == total_state

        vocab[s+j]=bMergd
        merges.append(mxMrg)
        total_loop_time+=time.perf_counter()-loop_start_time

    log(f"finished. merging (s): {time.perf_counter()-merge_start_time:.3f} total (s): {time.perf_counter()-start_time:.3f}", prio="main")
    log(f"total loop time: {total_loop_time:.3f} (s) - total heap update time: {total_heap_update:.3f} - total inner merge time: {total_inner_merged:.3f}", prio="main")
    return vocab, merges
        

if __name__ == "__main__":
    # vocab, merges = train_bpe("data/fake_datal.txt", 400,["<|endoftext|>"])
    # vocab, merges = train_bpe("data/TinyStoriesV2-GPT4-train.txt", 10000,["<|endoftext|>"])
    vocab, merges = train_bpe("data/owt_train.txt", 32000,["<|endoftext|>"])

    SAVE_LOC="tokenizers/OWT32k/"
    os.makedirs(SAVE_LOC,exist_ok=True)

    with open(f"{SAVE_LOC}/bpe_merges.pkl","wb") as f:
        pickle.dump(merges,f,protocol=pickle.HIGHEST_PROTOCOL)

    with open(f"{SAVE_LOC}/bpe_vocab.pkl","wb") as f:
        pickle.dump(vocab,f,protocol=pickle.HIGHEST_PROTOCOL)
