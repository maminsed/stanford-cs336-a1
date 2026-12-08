import regex as re

if __name__ == "__main__":
    data="low low low low low lower lower widest widest widest newest newest newest newest newest newest"
    PAT=r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    vocab = {bytes([i]):i+1 for i in range(256)}
    vocab['<|EOS|>'.encode("utf-8")] = 0
    NUM_ITERS=3
    

    tokens = [[bytes([b]) for b in w.encode("utf-8")] for w in data.split(" ")]
    for j in range(NUM_ITERS):
        mxMrg = (0,())
        cur_merges={} # tuple[bytes]: count

        for group in tokens:
            pt = group[0]
            for t in group[1:]:
                mrg = (pt,t)
                cur_merges[mrg] = cur_merges.get(mrg,0)+1
                mxMrg = max(mxMrg,(cur_merges[mrg],mrg))
                pt = t

        bMergd = mxMrg[1][0]+mxMrg[1][1]

        for idx in range(len(tokens)):
            group = tokens[idx]
            newg = [group[0]]
            for t in group[1:]:
                if (newg[-1],t) == mxMrg[1]:
                    # print((newg[-1],t), "==", mxMrg[1], (newg[-1],t) == mxMrg[1])
                    newg.pop()
                    newg.append(bMergd)
                else:
                    newg.append(t)
            tokens[idx] = newg

        print(bMergd)
        vocab[bMergd] = 257+j
