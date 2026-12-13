import pickle
from .bpe_traing import BPE_trainer
PATH='../data/TinyStoriesV2-GPT4-train.txt'
special_tokens=['<|endoftext|>']
trainer=BPE_trainer(PATH,special_tokens,32000)
vocab,merge=trainer.train()
# with open('/data/users/songshiyi/owt-train_bpe.pkl','wb') as f:
#     pickle.dump((vocab,merge),f)
