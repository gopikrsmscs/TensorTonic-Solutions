def bpe_train(text: str, target_vocab_size: int) -> dict:
    vocab={i:bytes([i]) for i in range(256)}
    tokens=list(text.encode("utf-8"));rules=[]
    while len(vocab)<target_vocab_size and len(tokens)>1:
        counts={}
        for index in range(len(tokens)-1):
            pair=(tokens[index],tokens[index+1]);counts[pair]=counts.get(pair,0)+1
        pair=min(counts,key=lambda item:(-counts[item],item[0],item[1]))
        new_id=len(vocab);rules.append(pair);vocab[new_id]=vocab[pair[0]]+vocab[pair[1]]
        merged=[];index=0
        while index<len(tokens):
            if index+1<len(tokens) and (tokens[index],tokens[index+1])==pair:merged.append(new_id);index+=2
            else:merged.append(tokens[index]);index+=1
        tokens=merged
    return {"merge_rules":[list(pair) for pair in rules],"new_tokens":[list(vocab[index]) for index in range(256,len(vocab))]}
