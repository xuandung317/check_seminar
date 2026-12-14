"""Dự đoán độ khó câu hỏi bằng ViT5 để cấp ngân sách token cho bộ chọn ngữ cảnh."""
import hashlib
import json
from pathlib import Path
import warnings

import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration
from safetensors.torch import load_file
from .config import LEVELS, BUDGETS

BASE = 'VietAI/vit5-base'
REV = '2209a38d735ede63e88f5aa52bcdc11a05a37b85'
LABELS = ('dễ','vừa','khó')


def load_vit5_tokenizer(base, **options):
    # ViT5 dùng BPE. Đọc trực tiếp tokenizer.json để giữ đúng cách tách từ của model.
    if Path(base).is_dir():
        path = Path(base) / "tokenizer.json"
    else:
        path = hf_hub_download(repo_id=base, filename="tokenizer.json", **options)
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_file(str(path)),
        pad_token="<pad>", eos_token="</s>", unk_token="<unk>",
    )


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def base_hash(net: torch.nn.Module) -> str:
    """So sánh trọng số gốc kể cả khi dùng bản sao offline khác đường dẫn."""
    digest = hashlib.sha256()
    for name, weight in net.named_parameters():
        digest.update(name.encode())
        digest.update(memoryview(weight.detach().cpu().contiguous().view(torch.uint8).numpy()))
    return digest.hexdigest()


def verify_checkpoint(checkpoint: Path, fingerprint: str, revision: str | None) -> None:
    meta_path = checkpoint.with_suffix('.json')
    if not meta_path.is_file():
        warnings.warn("Thiếu vit5.json, chưa xác minh được phiên bản ViT5.", stacklevel=2)
        return
    meta = json.loads(meta_path.read_text(encoding='utf8'))
    if tuple(meta['labels']) != LABELS:
        raise ValueError('ViT5 checkpoint label order mismatch')
    if revision and meta.get('revision') and meta['revision'] != revision:
        raise ValueError('ViT5 base revision mismatch')
    if meta.get('base_sha256') and meta['base_sha256'] != fingerprint:
        raise ValueError('ViT5 base weights mismatch')
    if meta.get('checkpoint_sha256') and file_hash(checkpoint) != meta['checkpoint_sha256']:
        raise ValueError('ViT5 checkpoint checksum mismatch')
    if not meta.get('base_sha256'):
        warnings.warn("Checkpoint cũ chưa có mã băm trọng số ViT5.", stacklevel=2)


def metrics(y,p):
    cm = torch.bincount(y.cpu()*3+p.cpu(),minlength=9).reshape(3,3)
    f1 = 2*cm.diag()/(cm.sum(0)+cm.sum(1)).clamp_min(1)
    return dict(macro_f1=f1.mean().item(),accuracy=cm.diag().sum().item()/len(y),confusion=cm.tolist())


class ViT5Router:
    def __init__(self, base=BASE, checkpoint=None):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        options = dict(revision=REV) if base == BASE else {}
        self.tok = load_vit5_tokenizer(base, **options)
        ids = self.tok(list(LABELS),add_special_tokens=False).input_ids
        if ids != [[1893],[901],[1016]]:
            raise ValueError('Expected the original VietAI/vit5-base tokenizer')
        self.ids = torch.tensor(ids,device=self.device).flatten()
        if hasattr(T5ForConditionalGeneration, "set_use_kernels"):
            options["use_kernels"] = False
        self.net = T5ForConditionalGeneration.from_pretrained(base, **options)
        self.revision = options.get('revision') or getattr(self.net.config, '_commit_hash', None)
        self.base_sha256 = base_hash(self.net)
        self.net.requires_grad_(False).eval()
        self.block = self.net.decoder.block[-1]
        # Checkpoint chỉ chứa trọng số đã tinh chỉnh của khối decoder cuối.
        if checkpoint:
            verify_checkpoint(Path(checkpoint), self.base_sha256, self.revision)
            self.block.load_state_dict(load_file(str(checkpoint)))
        self.net.to(self.device)

    @torch.no_grad()
    def encode(self, questions, batch=16):
        """Thêm tiền tố 'độ khó:' và mã hóa câu hỏi theo batch, trả về embedding và attention mask của encoder."""
        tokens = self.tok(['độ khó: '+q for q in questions],padding=True,
                          truncation=True,max_length=96,return_tensors='pt')
        mask = tokens.attention_mask.to(self.device)
        encoded = []
        for i in range(0,len(questions),batch):
            ids = tokens.input_ids[i:i+batch].to(self.device)
            encoded.append(self.net.encoder(input_ids=ids,attention_mask=mask[i:i+batch]).last_hidden_state)
        return torch.cat(encoded),mask

    def logits(self,h,mask):
        """Lấy logits của 'dễ', 'vừa', 'khó' ở bước decoder."""
        start = mask.new_full((len(h),1),self.net.config.decoder_start_token_id)
        return self.net(input_ids=None,encoder_outputs=(h,),attention_mask=mask,
                        decoder_input_ids=start,use_cache=False).logits[:,0,self.ids]

    @torch.no_grad()
    def probabilities(self,h,mask):
        """Dùng softmax để đổi logits của nhãn thành xác suất."""
        self.net.eval()
        return torch.cat([self.logits(x,m) for x,m in zip(h.split(16),mask.split(16))]).softmax(-1)

    def predict(self, questions, *, budgets=BUDGETS):
        """Chọn nhãn có xác suất cao nhất và tra ngân sách token tương ứng."""
        probs = self.probabilities(*self.encode(questions))
        return [dict(level=LEVELS[i],predicted_budget=budgets[i],scores=dict(zip(LEVELS,row)))
                for i,row in zip(probs.argmax(1).tolist(),probs.tolist())]

    @staticmethod
    def select(pool, policy, decision, *, budgets=BUDGETS):
        """Chọn căn cứ với ngân sách dự đoán và thử mốc cao hơn nếu chưa chọn được chunk nào."""
        for budget in budgets[budgets.index(decision["predicted_budget"]):]:
            prompt, ids, diag = pool.select(policy, fixed=budget)
            if ids:
                break
        return prompt, ids, {**diag, **decision, "escalated": budget != decision["predicted_budget"]}
