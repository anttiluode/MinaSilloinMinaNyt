# MinaSilloinMinaNyt

**Does knowing how a model formed an answer help the next operation use it?** On Claude's RegisterLens tasks, this reader gained nothing over a nonlinear reader given just the final state. The two got exactly the same questions right across all 225 paired trials.

A toy example of the job is to take the opposite of *big* and turn the result into a comparative. Instead of passing the word *small* between steps, the continuous reader writes a vector into a slot in the second question. It can weight memories from training according to how much the current calculation resembles their recorded change between blocks 16 and 24.

## Planned test

Frozen Qwen3-1.7B. 75 examples per seed, repeated under three seeds. First-token hits averaged equally over tasks and seeds. The discrete reference reads the model's own intermediate word and reinstates its usual state. It has no access to the gold intermediate.

| Reader | Composition | Copy computed intermediate |
|---|---:|---:|
| Discrete reference | 61.7% | 93.2% |
| Copy-only linear | 23.1% | 24.9% |
| Mixed linear | 9.5% | 13.6% |
| Block 16 only | 0.6% | 0.0% |
| Both inputs, additive | 10.6% | 13.6% |
| Block 24 only, quadratic | 26.6% | 28.6% |
| Block 24 with matching change | 26.6% | 28.6% |
| Block 24 with someone else's change from the same task | 26.0% | 28.4% |

The planned primary test failed. Matching history beat mixed linear by 17.1 percentage points, quadratic by 0 and swapped by 0.6. Five points and two task wins were required for each. The secondary test passed, with a 15.1 point computed-copy gain over mixed linear, fully matched by quadratic. On ordinary noun copying all three reached 99.9%. No continuous reader in the planned set got a single next-of-next case right.

Swapping changed 46 final first-token choices. Only three of those changes affected correctness, two in favour of real history and one against. Four outputs differed from quadratic, all on errors.

## Exploratory checks

With the trained history reader held fixed, replacing the trace by the training mean scored 27.1%. Taking traces from the other two task families scored 24.9% and 26.5%. These controls were added after seeing a tie on the first seed. Donors cycle when task sizes differ.

The median cosine of the centered endpoint and its centered change was 0.995 on every seed. The test accidentally gave the reader two very similar directions. This makes the quadratic tie understandable, without establishing why either method succeeds. A follow-up used the separately scaled earlier state itself to condition the endpoint reader.

That follow-up scored 24.3% with the real block 16 state and 23.8% with swapped states. Neither beat the quadratic reader. These results concern this particular within-pass trace. Remembering a previous policy across experiences remains a different question.

## Files

[Plan](PLAN.md) committed before inference. [Methods and commands](METHODS.md). [Task and seed averages](summary.csv). [Paired item counts](paired.csv). Each items, extra and gate CSV contains individual token predictions. After the main scoring run use extra.py, similarity.py, gate.py, then paired.py to reproduce the additional checks. Paired wins and losses are from the history reader's perspective.
