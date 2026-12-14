"""Cập nhật trọng số trên train và chọn checkpoint theo macro-F1 trên validation."""
import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import save_file
from src.context_budgeting.vit5_router import BASE, LABELS, LEVELS, ViT5Router, file_hash, metrics
from script.split_vit5 import DATA, article


def save_block(block: torch.nn.Module, path: Path) -> None:
    """Đóng gói trọng số liền mạch trên CPU theo yêu cầu của safetensors."""
    state = {name: tensor.cpu().contiguous() for name, tensor in block.state_dict().items()}
    save_file(state, str(path))


def train(base,out,epochs):
    torch.manual_seed(42)
    router = ViT5Router(base)
    seen = set()

    # Kiểm tra tập dữ liệu, lấy nhãn đúng và mã hóa câu hỏi một lần.
    def prepare(split):
        rows = json.loads((DATA / (split+'.json')).read_text(encoding='utf8'))
        groups = set(map(article,rows))
        if seen & groups or any(q['split']!=split for q in rows):
            raise ValueError('Split overlap or incorrect labels')
        seen.update(groups)
        y = torch.tensor([LEVELS.index(q['difficulty']) for q in rows],device=router.device)
        return (*router.encode([q['question'] for q in rows]), y)
    h,m,y = prepare('train')
    vh,vm,vy = prepare('validation')

    # Chỉ huấn luyện block cuối của decoder và tăng trọng số cho lớp ít mẫu.
    router.block.requires_grad_(True)
    opt = torch.optim.AdamW(router.block.parameters(),lr=5e-5)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.bincount(y).float().rsqrt())
    out.mkdir(parents=True,exist_ok=True)
    best = -1
    history = []
    for epoch in range(1,epochs+1):
        router.block.train()
        # Xáo thứ tự câu train và cập nhật trọng số theo từng batch.
        for idx in torch.randperm(len(y),device=y.device).split(16):
            opt.zero_grad()
            loss = loss_fn(router.logits(h[idx],m[idx]),y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(router.block.parameters(),1.)
            opt.step()

        # Chấm trên validation và lưu checkpoint có macro-F1 cao nhất.
        score = metrics(vy,router.probabilities(vh,vm).argmax(1))
        history.append(score)
        print(epoch,score,flush=True)
        if score['macro_f1'] > best:
            best = score['macro_f1']
            chosen = epoch
            save_block(router.block, out / 'vit5.safetensors')

    # Lưu epoch được chọn và điểm validation của từng epoch.
    meta = dict(
        base=str(base), revision=router.revision, base_sha256=router.base_sha256,
        checkpoint_sha256=file_hash(out / 'vit5.safetensors'),
        split_sha256={s: file_hash(DATA / f'{s}.json') for s in ('train', 'validation')},
        seed=42, labels=LABELS, best_epoch=chosen, validation=history,
        epochs=epochs, batch_size=16, learning_rate=opt.defaults['lr'],
    )
    (out/'vit5.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf8')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',default=BASE)
    cli.add_argument('--out',type=Path,default=DATA.parent/'models')
    cli.add_argument('--epochs',type=int,default=6)
    args = cli.parse_args()
    if args.epochs < 1:
        cli.error('epochs must be positive')
    train(args.base,args.out,args.epochs)
