"""The pipeline's one VLM: Qwen3-VL-8B-Instruct run locally on the server GPU (no API quota). Text questions, optionally
with photos of the captured object (so answers describe THIS object, not a typical one).
Usage: from sf_vlm import ask, VLM_MODEL; text = ask(prompt, images=['a.jpg', ...])"""
import torch
VLM_MODEL = 'Qwen/Qwen3-VL-8B-Instruct'
_m = _p = None
def ask(prompt, images=(), max_new_tokens=1500, max_side=1024):
    global _m, _p
    if _m is None:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from transformers import BitsAndBytesConfig
        _p = AutoProcessor.from_pretrained(VLM_MODEL)                               # 8-bit weights: fits a 16 GB GPU (bf16 would need ~17.5 GB)
        _m = AutoModelForImageTextToText.from_pretrained(VLM_MODEL, quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map='cuda')
    from PIL import Image
    ims = []
    for p in images:
        im = Image.open(p).convert('RGB'); s = max_side / max(im.size)
        ims.append(im.resize((int(im.width * s), int(im.height * s))) if s < 1 else im)
    msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': im} for im in ims] + [{'type': 'text', 'text': prompt}]}]
    x = _p.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors='pt').to(_m.device)
    with torch.no_grad(): y = _m.generate(**x, max_new_tokens=max_new_tokens, do_sample=False)
    return _p.batch_decode(y[:, x['input_ids'].shape[1]:], skip_special_tokens=True)[0]
