# Tagged LoRA adapter for NLLB-200 (Azerbaijani ↔ Turkish)

Our own adapter (bonus), trained by `src/translate/finetune_tagged.py` in the Colab run of 13 Dec.
The base checkpoint stays frozen; only these weights were trained.

| | |
| --- | --- |
| base model | `facebook/nllb-200-distilled-600M`, revision `f8d333a098d19b4fd9a8b18f94170487ad3f821d` |
| method | LoRA, r = 16, alpha 32, dropout 0.05 on `q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2` |
| trained parameters | 8,650,752 of 623,724,544 (1.39%), float32 |
| data | OPUS TED2020 az–tr, 10,755 pairs, FLORES dev/devtest sentences removed, both directions with NLLB tags |
| selection | best step 1,000 of 1,345 by chrF++ on FLORES dev (first 300 items) |
| `adapter_model.safetensors` sha256 | `a577c5e7f9fb69d224ab4f607a57926def7ee910746adf1dcd8f5c87f8fd093c` |

Training record: `../TRAIN_RECORD.json`; dev scores: `../dev_scores.json`;
test translations made with it: `../azj_tur/` and `../tur_azj/`.

Load it on top of the frozen checkpoint:

```python
from src.translate import nllb
tokenizer, model = nllb.load(device="cuda", adapter="results/p4/adapter/weights")
```

or re-run a test direction:

```bash
python -m src.translate.reverse_routes --adapter results/p4/adapter/weights \
  --run-dir results/p4/adapter/tur_azj --device cuda
```
