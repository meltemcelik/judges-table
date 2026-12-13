"""One NLLB generator for every direction, with the exact baseline settings of src/eval.

It mirrors src.eval.evaluate_routes.generate (same checkpoint and revision, four beams, seed,
one sentence per call, no truncation, length-cap diagnostics) but takes the language pair as an
argument, so the reverse direction and the bonus adapter run under the same procedure.
"""
from datetime import datetime, timezone

from src.eval.evaluate_routes import CHECKPOINT, SETTINGS

REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
SEED = 20261212
PIVOT = "eng_Latn"


def load(revision=REVISION, device="cuda", adapter=None):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, revision=revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(CHECKPOINT, revision=revision).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).to(device)
    return tokenizer, model.eval()


def make_translate(tokenizer, model, device):
    import torch
    settings = dict(SETTINGS)

    def translate(text, source, target):
        tokenizer.src_lang = source
        encoded = tokenizer(text, return_tensors="pt", truncation=False).to(device)
        if encoded["input_ids"].shape[1] > 512:
            raise ValueError("input exceeds 512 tokens; refusing silent truncation")
        target_id = tokenizer.convert_tokens_to_ids(target)
        if target_id is None or target_id == tokenizer.unk_token_id:
            raise ValueError(f"missing target language token: {target}")
        with torch.inference_mode():
            tokens = model.generate(**encoded, forced_bos_token_id=target_id, **settings)
        diagnostics = {"input_tokens": encoded["input_ids"].shape[1], "output_tokens": tokens.shape[1],
                       "hit_length_cap": tokens.shape[1] >= settings["max_new_tokens"] + 1}
        return tokenizer.batch_decode(tokens, skip_special_tokens=True)[0], diagnostics

    return translate


def route_rows(rows, source_lang, target_lang, translate, revision, device, adapter=None):
    """Yield one completed row per input. Baseline: direct + pivot. With an adapter: direct only."""
    versions = {}
    for name in ("torch", "transformers"):
        try:
            versions[name] = __import__(name).__version__
        except ImportError:
            versions[name] = None
    for row in rows:
        out = dict(row)
        if adapter:
            text, diag = translate(row["source"], source_lang, target_lang)
            out.update(direct_adapter=text, generation_diagnostics={"direct_adapter": diag}, adapter=str(adapter))
        else:
            direct, d1 = translate(row["source"], source_lang, target_lang)
            english, d2 = translate(row["source"], source_lang, PIVOT)
            pivot, d3 = translate(english, PIVOT, target_lang)
            out.update(direct=direct, pivot_en=english, pivot=pivot,
                       generation_diagnostics={"direct": d1, "pivot_en": d2, "pivot": d3})
        out.update(output_kind="nllb", checkpoint=CHECKPOINT, revision=revision, settings=dict(SETTINGS),
                   seed=SEED, device=device, source_lang=source_lang, target_lang=target_lang,
                   pivot_lang=PIVOT, **versions,
                   generated_at=datetime.now(timezone.utc).isoformat())
        yield out
