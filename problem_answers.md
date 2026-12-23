### Problem: train_bpe:

Answer in [cs336_basics/pretokenization_example.py](cs336_basics/pretokenization_example.py)

### Problem: train_bpe_tinystories:

a. The results are in [tokenizers/TinyStoriesTrain10k/](tokenizers/TinyStoriesTrain10k/). It took around 85 seconds total and memory consumption was not calculated. the top 7 longest tokens in vocabulary are: 

1. 15, ` disappointment`
2. 15, ` accomplishment`
3. 14, ` unfortunately`
4. 14, ` understanding`
5. 14, ` uncomfortable`
6. 14, ` neighbourhood`
7. 14, ` granddaughter`

I guess it makes sense. I would expect 10k to be a reasonably big enough amount to include all the words in the vocab. I was kinda hoping it' a bit smaller tho, e.g. having grand and daughter as two seprate tokens instead of being combined into one.

b. The part that took the longest was pretokenization as kinda expected because it's a really big vocab and this step has to go through literally every single one.


### Problem: train_bpe_expts_owt

a. The results are in [tokenizers/OWT32k/](tokenizers/OWT32k/). It took 21 minutes and memory consumption was not calculated. the top 7 longest tokens in the vocabulary are: 

1. 64 `ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ`
2. 64 `----------------------------------------------------------------`
3. 48 `————————————————`
4. 32 `ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ`
5. 32 `________________________________`
6. 32 `================================`
7. 32 `................................`

It also makes sense for the longest ones to be kinda trash because owt is a web dataset and theres all kinda mistakes in web datasets. so it makes sense for large ones to be meaningless. This time however, the majority of time went into merging.

b. the two tokenizers are similar in the way that they initially start merging toward `the` (it's in their first 5 merges for both). Moreover, the fact that OWT's training data is the internet and TinyStories is a bit more curated there are more noisy tokens in the OWT training data (such as the top 7). Moreover, both tokenizers have tokens for things that could be more meaningful if broken down: e.g. uncomfortable = un + comfortable in tinystories and unconstitutional = un + constitutional in owt (personal thought).
