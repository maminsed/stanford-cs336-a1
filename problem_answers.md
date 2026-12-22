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
