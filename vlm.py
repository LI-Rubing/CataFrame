"""[6] Qwen3-VL loading and inference (Hugging Face transformers)."""
import time

import torch


def pick_dtype():
    """bf16 on GPUs that really support it (compute capability >= 8), else fp16; fp32 on CPU.

    (torch.cuda.is_bf16_supported() may report True on older GPUs via emulation,
    so the compute capability is checked directly.)
    """
    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16


class VLM:
    def __init__(self, model_name: str, quant: str = "none", max_new_tokens: int = 10,
                 revision: str | None = None):
        from frame_selectors.focus_adapter import require_remote_cuda
        require_remote_cuda()
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.revision = revision
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.dtype = pick_dtype()
        kwargs = {"dtype": self.dtype}
        if revision is not None:
            kwargs["revision"] = revision
        if torch.cuda.is_available():
            # one visible GPU: put everything on it; several: let accelerate split the model
            kwargs["device_map"] = "cuda:0" if torch.cuda.device_count() == 1 else "auto"
        if quant in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = (
                BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=self.dtype)
                if quant == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
        elif quant != "none":
            raise ValueError(f"unknown quant {quant!r}")

        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(model_name, **({"revision": revision} if revision else {}))
        self.processor.tokenizer.padding_side = "left"  # required for batched generation
        self.model = AutoModelForImageTextToText.from_pretrained(model_name, **kwargs).eval()
        print(f"loaded {model_name} (dtype={self.dtype}, quant={quant}) "
              f"in {time.time() - t0:.0f}s on {self.model.device}")

    @staticmethod
    def _messages(images, prompt):
        content = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": prompt})
        return [{"role": "user", "content": content}]

    def option_token_ids(self, n: int) -> list[int]:
        """Token ids of the answers "1".."n"; each must be exactly one token."""
        ids = [self.processor.tokenizer.encode(str(i), add_special_tokens=False)
               for i in range(1, n + 1)]
        if any(len(t) != 1 for t in ids):
            raise ValueError(f"options 1..{n} are not single tokens: {ids}")
        return [t[0] for t in ids]

    @torch.inference_mode()
    def _generate(self, conversations, option_ids=None):
        """Returns (texts, probs). probs[i]: softmax over the option tokens at the first
        generated position; None without option_ids."""
        inputs = self.processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", padding=True,
        ).to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                  do_sample=False, temperature=None, top_p=None, top_k=None,
                                  return_dict_in_generate=True,
                                  output_logits=option_ids is not None)
        new = out.sequences[:, inputs["input_ids"].shape[1]:]
        texts = [t.strip() for t in
                 self.processor.batch_decode(new, skip_special_tokens=True)]
        probs = [None] * len(texts)
        if option_ids is not None:
            probs = out.logits[0][:, option_ids].float().softmax(-1).tolist()
        return texts, probs

    @torch.inference_mode()
    def _option_probs(self, conversations, option_ids):
        inputs = self.processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", padding=True,
        ).to(self.model.device)
        # left padding: the last position predicts the first answer token for every item
        logits = self.model(**inputs, logits_to_keep=1).logits[:, -1, option_ids]
        return logits.float().softmax(-1).tolist()

    def option_probs(self, batch, option_ids, batch_size: int = 8):
        """Probabilities of the answer options for each (images, prompt), one forward pass each.

        The same numbers as `probs` from generate(), without generating any text. Used by frame
        selectors that ask the model (frame_selectors/scorer.py). Returns (probs, seconds).
        """
        convs = [self._messages(ims, p) for ims, p in batch]
        probs, i, bs, t0 = [], 0, batch_size, time.time()
        while i < len(convs):
            try:
                probs += self._option_probs(convs[i:i + bs], option_ids)
                i += bs
            except torch.cuda.OutOfMemoryError:
                if bs == 1:
                    raise
                bs = 1
                torch.cuda.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return probs, time.time() - t0

    def generate(self, batch, option_ids=None):
        """batch: list of (images: list[PIL.Image], prompt: str).

        Returns (outputs, probs, latency_per_item_sec, used_batch_size).
        On CUDA OOM the batch is retried one item at a time.
        """
        convs = [self._messages(ims, p) for ims, p in batch]
        t0 = time.time()
        try:
            outs, probs = self._generate(convs, option_ids)
            bs = len(convs)
        except torch.cuda.OutOfMemoryError:
            if len(convs) == 1:
                raise
            print(f"\n  OOM with batch={len(convs)}, falling back to batch=1")
            torch.cuda.empty_cache()
            t0 = time.time()
            parts = [self._generate([c], option_ids) for c in convs]
            outs = [t for texts, _ in parts for t in texts]
            probs = [p for _, ps in parts for p in ps]
            bs = 1
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return outs, probs, (time.time() - t0) / len(convs), bs
