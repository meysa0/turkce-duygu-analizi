"""Ayrı CUDA ortamında BERTurk kısmi ince ayarı. Mevcut SVM dosyalarına dokunmaz."""
import argparse, json, math, random, time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from transformers import BertForSequenceClassification, BertTokenizerFast, get_linear_schedule_with_warmup

parser=argparse.ArgumentParser()
parser.add_argument('veri',type=Path)
parser.add_argument('model',type=Path)
parser.add_argument('cikti',type=Path)
parser.add_argument('--test',action='store_true')
args=parser.parse_args()
args.cikti.mkdir(exist_ok=True,parents=True)
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if not torch.cuda.is_available():
    raise RuntimeError('CUDA destekli PyTorch gerekli')
print(torch.cuda.get_device_name())
labels=['Nötr','Olumlu','Olumsuz']
parts=defaultdict(list)
with args.veri.open(encoding='utf8') as f:
    for line in f:
        name,text,label=json.loads(line)
        if not args.test or name!='egitim':
            parts[name].append((text,labels.index(label)))
tokenizer=BertTokenizerFast.from_pretrained(str(args.model),local_files_only=True,do_lower_case=False)
model=BertForSequenceClassification.from_pretrained(str(args.model),num_labels=3,
    id2label=dict(enumerate(labels)),label2id={l:i for i,l in enumerate(labels)},
    local_files_only=True,use_safetensors=True).cuda()
dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16)

def encode(rows):
    texts,y=zip(*rows)
    ids=tokenizer(list(texts),max_length=96,truncation=True,return_token_type_ids=False,
                  return_attention_mask=False)['input_ids']
    return ids,np.array(y)

def batches(ids,size,shuffle=False):
    idx=list(range(len(ids)))
    if shuffle: random.shuffle(idx)
    idx.sort(key=lambda i:len(ids[i]))
    steps=[idx[i:i+size] for i in range(0,len(idx),size)]
    if shuffle: random.shuffle(steps)
    for inds in steps:
        w=8*math.ceil(len(ids[inds[-1]])/8)
        x=np.zeros((len(inds),w),dtype=np.int64)
        for k,i in enumerate(inds):x[k,:len(ids[i])]=ids[i]
        x=torch.from_numpy(x).cuda()
        yield inds,dict(input_ids=x,attention_mask=x.ne(tokenizer.pad_token_id).long())

if not args.test:
    ids,y=encode(parts.pop('egitim'))
    assert len(y)==30240
    model.bert.embeddings.requires_grad_(False)
    for layer in model.bert.encoder.layer[:-4]:
        layer.requires_grad_(False)
    params=[p for p in model.bert.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([{'params':params,'lr':4e-5},
                           {'params':model.classifier.parameters(),'lr':2e-4}],weight_decay=.01)
    steps=math.ceil(len(y)/32)*2
    sched=get_linear_schedule_with_warmup(opt,int(steps*.1),steps)
    weights=torch.tensor(np.sqrt(len(y)/(3*np.bincount(y))),device='cuda',dtype=torch.float)
    loss_fn=torch.nn.CrossEntropyLoss(weight=weights)
    start=time.time()
    for e in range(2):
        model.train()
        total=0
        for i,(inds,features) in enumerate(batches(ids,32,True),1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=dtype):
                logits=model(**features).logits
                loss=loss_fn(logits,torch.tensor(y[inds],device='cuda'))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total+=loss.detach()
            if i%200==0 or i==1:
                print(e+1,i,'loss',round(total.item()/i,4),'s',round(time.time()-start))
        if not torch.isfinite(total): raise ValueError('Eğitim kaybı geçersiz')
    model.save_pretrained(args.cikti/'model',safe_serialization=True)
    tokenizer.save_pretrained(args.cikti/'model')

model.eval()
metrics={}
with torch.inference_mode():
    for name,rows in parts.items():
        ids,y=encode(rows)
        pred=np.zeros_like(y)
        for inds,features in batches(ids,64):
            with torch.autocast('cuda',dtype=dtype):
                pred[inds]=model(**features).logits.argmax(-1).cpu().numpy()
        cm=np.bincount(y*3+pred,minlength=9).reshape(3,3)
        f1=2*cm.diagonal()/(cm.sum(0)+cm.sum(1)).clip(min=1)
        metrics[name]=dict(n=len(y),dogru=int(cm.trace()),makro_f1=float(f1.mean()),etiketler=labels,matris=cm.tolist())
        print(name,metrics[name])
(args.cikti/'sonuc.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf8')
