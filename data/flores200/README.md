# Frozen FLORES-200 inputs

Source: the original FLORES-200 archive linked from the
[official README](https://github.com/facebookresearch/flores/blob/main/flores200/README.md):
<https://tinyurl.com/flores200dataset> (redirects to Meta's download server).
License: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Attribution: NLLB Team et al., *No Language Left Behind: Scaling Human-Centered
Machine Translation*, 2022. This is FLORES-200, not the later FLORES+ release.

`azj_tur_devtest.jsonl` contains all 1,012 aligned `azj_Latn` source and
`tur_Latn` reference rows in original order, with split-qualified, one-based
line IDs. These IDs are project IDs; no claim is made that they are the
upstream metadata IDs. The manifest records original text-file SHA256 hashes,
the JSONL SHA256 hash, and the UTC freeze timestamp. It was saved before
running any NLLB generation in this pilot. Generation and metric smoke tests
use separate `dev` examples; these do not replace or filter the test set.

Alignment follows the archive's README: each language file and metadata file
uses the same sentence order. This checks file counts and positional pairing;
it does not independently establish semantic correctness of each reference.
