from .pretokenization_example import find_chunk_boundaries 
import regex as re
import threading
import multiprocessing as mp
from collections import Counter
import time
from collections import defaultdict
import heapq
process_num=64
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class _HeapEntry:
    __slots__ = ("frequency", "pair")

    def __init__(self, frequency, pair):
        self.frequency = frequency
        self.pair = pair

    def __lt__(self, other):
        # heapq is a min-heap; BPE chooses the largest (frequency, pair).
        if self.frequency != other.frequency:
            return self.frequency > other.frequency
        return self.pair > other.pair

def flatten(pair):
    result=[]
    for item in pair:
        if isinstance(item,(list,tuple)):
            result.extend(flatten(item))
        else:
            result.append(item)
    return result
def update(lst,index,condidator_counter,count,first_literal,second_literal):
    for idx in index:
        if idx<len(lst)-1:
            pair=(lst[idx],lst[idx+1])
            condidator_counter[pair]+=count
            if lst[idx+1]==lst[idx] and (second_literal,first_literal) in condidator_counter:
                condidator_counter[(second_literal,first_literal)]-=count
            elif lst[idx+1]!=lst[idx] and (second_literal,lst[idx+1]) in condidator_counter:
                condidator_counter[(second_literal,lst[idx+1])]-=count
        if idx!=0:
            pair=(lst[idx-1],lst[idx])
            if lst[idx-1]!=lst[idx]:
                condidator_counter[pair]+=count
            if lst[idx-1]==lst[idx]:
                pass
            elif lst[idx-1]!=lst[idx] and (lst[idx-1],first_literal) in condidator_counter:
                condidator_counter[(lst[idx-1],first_literal)]-=count
    return
        
    
class BPE_trainer():
    def __init__(self,input_path=None,special_tokens=None,vocab_size=10000):
        #print(bytes([2, 3])) # b'\x02\x03'
        #bytes(256)          # ✅ 不报错！生成 256 个零字节 b'\x00'*256
        special_tokens = [] if special_tokens is None else special_tokens
        special_tokens_bytes=[] 
        for i in range(len(special_tokens)):
            special_tokens_bytes.append(special_tokens[i].encode('utf-8'))
        start=len(special_tokens_bytes) 
        self.vocab=dict(zip(range(start),special_tokens_bytes))
        byte_list=[bytes([i]) for i in range(256)]
        self.vocab=self.vocab | dict(zip(range(start,256+start),byte_list))
        self.input_path=input_path
        self.special_tokens=special_tokens
        self.vocab_size=vocab_size
        self.merges=[]
        self.boundaries=[]
        self.cur=256+start 
    def process(self,slices):
        pattern='|'.join([re.escape(token) for token in self.special_tokens])
        res=[]
        for slice in slices:
            start=self.boundaries[slice]
            end=self.boundaries[slice+1]
            res_list=[]
            if start < end:
                with open(self.input_path,'rb') as f:
                    f.seek(start)
                    chunk=f.read(end-start)
                    chunk=chunk.decode('utf-8',errors='ignore')
                    res_list=re.split(pattern,chunk)
                    for item in res_list:
                        res+=re.findall(PAT,item)
        return Counter(res)
    def pre_tokenization(self):
        with open(self.input_path,'rb') as f:
            self.boundaries=find_chunk_boundaries(f,2*process_num,self.special_tokens[0].encode('utf-8'))
        extra_num=2*process_num-len(self.boundaries)+1
        self.boundaries+=[self.boundaries[-1]]*extra_num
        count=Counter()
        task_args=[(i,i+process_num) for i in range(process_num)]
        with mp.Pool(process_num) as pool:
            results=pool.map(self.process,task_args)
        for res in results:
            count+=res
        return count

    def train(self):
        pre_tokenization_start_time=time.time()
        count=self.pre_tokenization()       
        pre_tokenization_end_time=time.time()
        print(f"Pre-tokenization took {pre_tokenization_end_time - pre_tokenization_start_time:.2f} seconds.")
        #候选集合
        training_start_time=time.time()
        condidator_count=Counter()
        now_list=[]
        list_count=[]
        pair2literal: dict[tuple[bytes,bytes],set[int]]=defaultdict(set)
        #no problem
        prepare_start=time.time()
        for key,value in count.items():
            item_bytes=bytes(key,encoding='utf-8')
            # now_list.append(list(item_bytes))
            now_list.append([item_bytes[i:i+1] for i in range(len(item_bytes))])
            list_count.append(value)
            for i in range(len(item_bytes)-1):
                pair=(item_bytes[i:i+1],item_bytes[i+1:i+2])
                condidator_count[pair]+=value
                pair2literal[pair].add(len(now_list)-1)
        prepare_end=time.time()
        print(f'prepare time{prepare_end-prepare_start:.2f} second')
        active_entries = {
            pair: _HeapEntry(frequency, pair)
            for pair, frequency in condidator_count.items()
            if frequency > 0
        }
        heap = list(active_entries.values())
        heapq.heapify(heap)
        select_time=0
        update_time=0
        while True:
            #选出最大的
            select_start=time.time()
            if self.cur >= self.vocab_size:
                break
            while heap:
                entry = heapq.heappop(heap)
                if active_entries.get(entry.pair) is entry:
                    break
            else:
                break
            most_freq = entry.pair
            self.merges.append(most_freq)
            literal=b''.join(flatten(most_freq))
            #假如词汇表
            self.vocab[self.cur]=literal
            self.cur+=1
            if self.cur%1000==0:
                print(f"now self.cur is {self.cur}")
            select_end=time.time()
            select_time+=select_end-select_start
            
            #更新计数
            update_start=time.time()
            changed_pairs = {most_freq}
            # del condidator_count[most_freq]
            for idx in pair2literal[most_freq]:
                list_literal=now_list[idx]
                count=list_count[idx]
                index=[]
                find_literal=most_freq[0]
                second_literal=most_freq[1]
                start=0
                while True:
                    try:
                        j=list_literal.index(find_literal,start)
                    except:
                        break
                    if j>=len(list_literal)-1:
                        break
                    else:
                        if list_literal[j+1]==second_literal:
                            if j!=0:
                                start=j-1
                                before=(list_literal[start],list_literal[start+1])
                                condidator_count[before]-=count
                                changed_pairs.add(before)
                                add_before=(list_literal[start],literal)
                                condidator_count[add_before]+=count
                                changed_pairs.add(add_before)
                                pair2literal[add_before].add(idx)
                            center=most_freq
                            condidator_count[center]-=count
                            if j+2 <len(list_literal):
                                after=(list_literal[j+1],list_literal[j+2])
                                condidator_count[after]-=count 
                                changed_pairs.add(after)
                                add_after=(literal,list_literal[j+2])
                                condidator_count[add_after]+=count
                                changed_pairs.add(add_after)
                                pair2literal[add_after].add(idx)   
                            list_literal[j:j+2]=[literal]
                            
                            # index.append(j)
                    start=j+1
                # update(list_literal,index,condidator_count,count,find_literal,second_literal)
            for pair in changed_pairs:
                frequency = condidator_count[pair]
                if frequency > 0:
                    new_entry = _HeapEntry(frequency, pair)
                    active_entries[pair] = new_entry
                    heapq.heappush(heap, new_entry)
                else:
                    active_entries.pop(pair, None)
                    condidator_count.pop(pair, None)
            if len(heap) > 4 * max(1, len(active_entries)):
                heap = list(active_entries.values())
                heapq.heapify(heap)
            update_end=time.time()
            update_time+=update_end-update_start
        print(f'select took {select_time:.2f} seconds')
        print(f'update took {update_time:.2f} seconds')
        training_end_time=time.time()
        print(f"Training took {training_end_time - training_start_time:.2f} seconds.")
        return self.vocab,self.merges
                    
                            
    def __str__(self):
        #默认只对key进行遍历，故用item
        for key,value in self.vocab.items():
            assert type(key)==int
            assert type(value)==bytes
            # assert key==int.from_bytes(value,'big')
        return 'key type is int, value type is bytes'
if __name__=="__main__":
    bpe=BPE_trainer()
    print(bpe)
