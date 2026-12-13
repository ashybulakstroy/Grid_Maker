"""Build masked digit prototypes and a CPU CNN from successful receipt crops."""
import argparse,base64,json,re,sys
from pathlib import Path
import cv2,numpy as np,torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'App/ocr'))
from thermal_digits import slots,predict,footer_slots,masked_rank


def examples(data):
    for r in data:
        if r['status']!='match':continue
        for row in r['rows']:
            c=row['cells']['price']
            label=re.sub(r'[TтТt₸\s]','',c['text'])
            if not label.isdecimal() or (c.get('confidence') or 0)<.94:continue
            raw=r['crops'][str(row['row_id'])+'_price']
            im=cv2.imdecode(np.frombuffer(base64.b64decode(raw),np.uint8),0)
            cells=slots(im)
            if len(cells)!=len(label):continue
            for d,(_,a) in zip(label,cells):
                if .08<(a>.45).mean()<.65:
                    yield r['id'],int(d),a


def stress_test(samples,w):
    rng=np.random.default_rng(42)
    truth=[]; images=[]; ranks=[]
    for n,k,v in samples:
     center=rng.integers(4,16)
     a=cv2.warpAffine(v,np.float32([[1,.03,rng.uniform(-1,1)],[.01,1,rng.uniform(-1,1)]]),(20,26))
     a[:,center-3:center+4]=0
     a=cv2.GaussianBlur(a,(5,5),1.2)+rng.normal(0,.04,a.shape)
     images.append(a)
     truth.append(k)
     t=masked_rank(a,center,w['templates'])
     ranks.append(t[0] if t else -1)
    cnn=predict(np.array(images),w).argmax(1)
    ranks=np.array(ranks)
    print(len(truth),'cnn',sum(cnn==truth),'masked',sum(ranks==truth),'agree',sum(cnn==ranks),'agree right',sum((cnn==ranks)&(cnn==truth)))


def train(source,out):
    torch.manual_seed(38)
    torch.set_num_threads(4)
    rng=np.random.default_rng(38)
    data=json.loads(source.read_text(encoding='utf8'))
    samples=list(examples(data))
    ids,y,x=map(np.array,zip(*samples))
    test=ids%5==0
    groups=[np.flatnonzero((y==d)&~test) for d in range(10)]
    print('train',len(set(ids[~test])),[len(g) for g in groups],'test',len(set(ids[test])),test.sum(),flush=True)
    if not all(len(g) for g in groups) or not test.any():raise ValueError('Need all ten classes and held out photos')
    templates=np.array([np.median(x[g],axis=0) for g in groups])
    net=nn.Sequential(nn.Conv2d(1,12,3),nn.ReLU(),nn.MaxPool2d(2),
                      nn.Conv2d(12,24,3),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(360,10))
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    for step in range(420):
        labels=rng.integers(0,10,96)
        batch=torch.tensor(x[[rng.choice(groups[d]) for d in labels]])[:,None]
        affine=torch.eye(2,3).repeat(len(batch),1,1)+torch.randn(len(batch),2,3)*.045
        affine[:,0,2]*=2
        batch=nn.functional.grid_sample(batch,nn.functional.affine_grid(affine,batch.shape,align_corners=False),align_corners=False)
        gap=torch.randint(-3,22,(len(batch),1,1,1))
        batch*=((torch.arange(20)-gap).abs()>torch.randint(0,5,gap.shape))
        if step%2:batch=nn.functional.avg_pool2d(batch,3,1,1)
        logits=net(batch+torch.randn_like(batch)*.045)
        loss=nn.functional.cross_entropy(logits,torch.tensor(labels,dtype=torch.long))
        opt.zero_grad()
        loss.backward()
        opt.step()
    weights={k:v.detach().numpy() for k,v in net.state_dict().items()}
    np.testing.assert_allclose(predict(x[test],weights),net(torch.tensor(x[test])[:,None]).softmax(1).detach().numpy(),atol=1e-5)
    bold=[[] for _ in range(10)]
    for r in data:
        if r['id'] not in ids[~test]:continue
        text=re.sub(r'\s+','',r['total'])
        m=re.fullmatch(r'(\d{3,})[.,]\d\d[тТtT₸]?',text)
        if not m:continue
        im=cv2.imdecode(np.frombuffer(base64.b64decode(r['crops']['0_total']),np.uint8),0)
        for d,(_,a) in zip(m[1][-3:],footer_slots(im)):bold[int(d)].append(a)
    print('footer samples',list(map(len,bold)))
    footer=np.array([np.median(group,axis=0) if group else templates[d] for d,group in enumerate(bold)])
    np.savez_compressed(out,templates=templates,footer=footer,train_ids=np.unique(ids[~test]),**weights)
    stress_test([s for s in samples if s[0]%5==0],dict(weights,templates=templates))
    for w in [0,5,7]:
        a=x[test].copy()
        if w:a*=np.abs(np.arange(20)-rng.integers(3,17,(len(a),1,1)))>w//2
        print('gap',w,'accuracy',np.mean(predict(a,weights).argmax(1)==y[test]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    train(args.source,args.out)
