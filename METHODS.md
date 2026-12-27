# MinaSilloinMinaNyt · Minä silloin, minä nyt

Can a reader use a trace of how an answer was formed to make it usable by the next operation?

## Design

A frozen Qwen3-1.7B answers a question. At its last input position we record the state after block 24 (X) and its change since the end of block 16 (D). The reader is fitted to predict a vector for the neutral slot after block 8 of a new prompt. During evaluation every continuous reader writes directly into that slot. For comparison the oracle decodes the intermediate word and looks up its state in the original word frame.

The history reader gives a stored example j weight proportional to (X dot Xj) times (1 + D dot Dj), before combining its fitted ridge coefficients. The effective linear reader of X therefore depends on D. The two feature blocks are centered on their weighted training means and scaled by RMS length. This is a fixed bank of fitted examples. It has no online updating, autobiographical memory or physical clock. The trace runs across depth within one forward pass.

The swapped control keeps X exactly fixed and cyclically shifts D by one item inside the same task. The additive reader gets both sources without the interaction. The quadratic baseline uses X in both slots. The early reader gets block 16 alone. Copy-only uses just copy training examples. Linear uses mixed training examples and only X.

### Evaluation

Three tasks from [RegisterLens](https://github.com/anttiluode/RegisterLens), identical questions across seeds. Prompts, demonstrations, fit splits and outputs may vary by seed. All readers within each seed receive the same first-step states and the same second-step frames. The validation partition is reserved and unused. Operation examples have weight ten. No task label is supplied to the learned readout. The extra word exclusions apply to fit targets and query pairs, not every demonstration token. As in the original, test material may occur in few-shot prompts.

Composition scores the first token of an acceptable final answer. Computed copy asks for the first token of the actual intermediate in a separate copy frame. A first-token match need not identify a complete word. Ordinary noun copy is measured on the held-out copy split. For continuous arms the generated word is used by the evaluation harness to construct matched prompts and score outputs, never as an input feature to the bridge. Scores are macro averages, giving each task equal weight.

The original 13% mixed result is context, not a paired baseline. Here we also filter the copy vocabulary against the confirmation items and decoded intermediates, use fixed ridge settings, and do not reproduce the original validation prompt RNG sequence. This changes examples even at seed 7.

### Reproduce

Use the cached model specified in ProceduralAImemory/lm.py. Tested on Windows with Python 3.13 and CUDA PyTorch 2.7.1. Set ANTTI_ROOT to a directory containing these separate Git checkouts with their run files.

- RegisterLens at c64b3cd1e99404fbdb3c40c26a545e9aba1b7c24
- ProceduralAImemory at 4d01810a8fc1833a8c1a476e4a9d68b9ef293b8b

From this repository in PowerShell, use a fresh local cache for each new run.

    $env:ANTTI_ROOT = 'D:/anttiluode'
    $env:MINA_CACHE = './cache'
    py -3.13 checks.py
    py -3.13 prepare.py
    py -3.13 readers.py
    py -3.13 summarize.py

Only use your own trusted tensor cache. prepare.py skips seeds with existing cache files. The cache and weights are excluded from this package.
