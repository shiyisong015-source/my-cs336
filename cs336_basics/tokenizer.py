import pickle
from collections.abc import Iterable
import concurrent.futures as cf
import sys
import regex as re
from .pretokenization_example import find_chunk_boundaries
THREAD_NUM=64
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PRETOKEN_RE = re.compile(PAT)
#将文本按照special token分块
def chunk_text(text,special_tokens,chunk_num):
    if len(special_tokens)==0:
        return [0,len(text)]
    pattern='|'.join([re.escape(token) for token in special_tokens])
    boundaries=[0]
    for match in re.finditer(pattern,text):
        if match.start()-boundaries[-1]<len(text)//chunk_num:
            continue
        if len(boundaries)>=chunk_num:
            break
        boundaries.append(match.start())
        
    boundaries.append(len(text))
    return boundaries
class tokenizer():
    def __init__(self,vocab,merges,special_tokens=None):
        '''
        Construct a tokenizer from a given  vocabulary, list of merges, and (optionally) a list of special tokens. 
        This function should accept  3See en.wikipedia.org/wiki/Specials_(Unicode_block)#Replacement_character for more information about the Unicode replacement character. 
        the following parameters: 
        vocab: dict[int, bytes] 
        merges: list[tuple[bytes, bytes]] 
        special_tokens: list[str] | None = None
        '''
        self.vocab=vocab
        self.merges=merges
        self._merge_ranks = {pair: rank for rank, pair in enumerate(merges)}
        self.special_tokens=special_tokens if special_tokens else []
        self.index_dict={}
        for key,value in self.vocab.items():
            self.index_dict[value]=key
    @classmethod
    def from_files(cls,vocab_filepath,merge_filepath,special_tokens=None):
        '''
        Construct a tokenizer from a given  vocabulary, list of merges, 
        and (optionally) a list of special tokens. 
        This function should accept  3See en.wikipedia.org/wiki/Specials_(Unicode_block)#Replacement_character for more information about the Unicode replacement character. 
        the following parameters:  
        vocab: dict[int, bytes] 
        merges: list[tuple[bytes, bytes]] 
        special_tokens: list[str] | None = None
        '''
        with open(vocab_filepath,'rb') as f:
            vocab=pickle.load()
        with open(merge_filepath,'rb') as f:
            merges=pickle.load()
        return cls(vocab, merges, special_tokens)
    def _encode_pretoken(self, text):
        data = text.encode("utf-8")
        tokens = [data[i:i + 1] for i in range(len(data))]
        next_rank = 0
        while len(tokens) > 1:
            best_pair = None
            best_rank = len(self.merges)
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                rank = self._merge_ranks.get(pair)
                if rank is not None and next_rank <= rank < best_rank:
                    best_pair = pair
                    best_rank = rank
            if best_pair is None:
                break
            first, second = best_pair
            merged = first + second
            i = 0
            while i < len(tokens) - 1:
                if tokens[i] == first and tokens[i + 1] == second:
                    tokens[i:i + 2] = [merged]
                i += 1
            next_rank = best_rank + 1
        for token in tokens:
            yield self.index_dict[token]

    def _iter_text(self, chunk):
        specials = sorted(self.special_tokens, key=len, reverse=True)
        pattern = "(" + "|".join(re.escape(token) for token in specials) + ")"
        blocks = re.split(pattern, chunk) if specials else [chunk]
        for block in blocks:
            if block in specials:
                yield self.index_dict[block.encode("utf-8")]
            else:
                for match in PRETOKEN_RE.finditer(block):
                    yield from self._encode_pretoken(match.group())

    def text_handle(self, chunk):
        return list(self._iter_text(chunk))
    
    def encode(self,text:str) -> list[int]:
        if text=='':
            return []
        specials = sorted(self.special_tokens, key=len, reverse=True)
        # chunk_boundaries=chunk_text(text,specials,THREAD_NUM)
        # if len(chunk_boundaries)<THREAD_NUM+1:
        #     extern_num=THREAD_NUM+1-len(chunk_boundaries)
        #     chunk_boundaries+=[chunk_boundaries[-1]]*extern_num
        # args=[text[chunk_boundaries[i]:chunk_boundaries[i+1]] for i in range(THREAD_NUM)]
        # res=[]
        # with cf.ThreadPoolExecutor(max_workers=THREAD_NUM) as mt:
        #     for token_ids in mt.map(self.text_handle,args):
        #         res+=token_ids
        res=self.text_handle(text)
        return res
    def encode_iterable(self,iterable:Iterable[str])->Iterable[int]:
        '''Given an iterable of  strings (e.g., a Python file handle), return a generator   that lazily yields token IDs. 
        This is required for memory-efficient tokenization of large files that we cannot directly load into memory.'''
        cur = ""
        specials = sorted(self.special_tokens, key=len, reverse=True)
        max_len = max(map(len, specials), default=0)
        pattern = "|".join(re.escape(token) for token in specials)
        special_re = re.compile(pattern) if pattern else None
        for chunk in iterable:
            cur += chunk
            if sys.getsizeof(cur) < 8192:
                continue
            if special_re is not None:
                confirmed_end = 0
                for match in special_re.finditer(cur):
                    if len(cur) - match.start() < max_len:
                        break
                    confirmed_end = match.end()
                if confirmed_end:
                    yield from self._iter_text(cur[:confirmed_end])
                    cur = cur[confirmed_end:]

            # A special token that needs more input can begin in this suffix.
            safe_end = max(0, len(cur) - max_len)
            blocks = PRETOKEN_RE.findall(cur, 0, safe_end)
            if len(blocks) > 2:
                for block in blocks[:-2]:
                    yield from self._encode_pretoken(block)
                retained_start = safe_end - len(blocks[-2]) - len(blocks[-1])
                cur = cur[retained_start:]

        yield from self._iter_text(cur)
            
    def decode(self,ids:list[int])->str:
        '''Decode a sequence of token IDs into text.'''
        str_bytes=map(lambda x: self.vocab[x],ids)
        str_bytes=b''.join(str_bytes)
        return str_bytes.decode('utf-8',errors="replace")
