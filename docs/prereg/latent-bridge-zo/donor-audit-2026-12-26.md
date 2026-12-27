# A fixed-question donor check

Retrospective analysis of the described-concept pilot. This is not a
preregistration. The observations reuse the fitted Qwen2.5 Instruct
0.5B to 1.5B maps and one host. No new model run.

[Counts](../../superpowers/research/2026-12-20-latent-bridge-zo/cells-donor-panel.json)
and [recount](../../superpowers/research/2026-12-20-latent-bridge-zo/donor_panel.py).
Pass the directory of the three named, checksum-verified row archives
to the script. These archives are external to this repository. The tests use
constructed inputs and do not reproduce the archived runs.
The script checks every seed completion and matches question
keys including candidate order. The keys retain the template, wording
and correct choice across all sites. Do not mix in keyword controls,
which change the mapping.

## Does changing the donor move the answer toward it?

For each question, keep the receiver carrier fixed. Index each
prediction by the option matching the injected donor, including
the intact option. Pool the four derangements, the in-candidate donor
and the within-type donor, counting repeated donors once and checking
identical responses. Score agreement with the donor, even when that
means answering the original question incorrectly. A constant choice
per question matches exactly one of four distinct donors.

Of 656 questions, 440 cover all four sources (143 original concepts).
The following counts use this common subset. The denominator for
matches is 1,760. For constant responses it is 440.

| Sender | Receiver | Matches | Constant responses | All four matched |
|---|---|---:|---:|---:|
| Last description token, block 21 | Block 0 | 605 | 224 | 4 |
| Final prompt token, block 21 | Block 0 | 583 | 218 | 2 |
| Last description token, block 17 | Block 0 | 521 | 229 | 0 |
| Last description token, block 21 | Embedding | 566 | 255 | 1 |
| Final prompt token, block 21 | Embedding | 603 | 238 | 2 |
| Last description token, block 17 | Embedding | 526 | 258 | 3 |

At the first site, 1,397 choices are A, despite exactly 440 A donors.
In the full grid of 656 × 4, only 2,401 source choices are observed.
Even assigning all missing choices to mismatches leaves 815 matches,
above the constant-choice count of 656. This rules out a fixed
per-question letter as the entire explanation of the observed excess.
It cannot distinguish a lexical cue from compositional meaning.
The top two sites swap places between the two receiver targets on the
complete subset. Description end at block 17 ranks last for both.
The bounds for the whole grid overlap.

## Separate readout sensitivity from source following

Among the original 656 intact questions, moving from description end
to prompt end at sender block 21 and receiver block 0 gives 224 to 223
correct. The 160 switches comprise 56 gains, 57 losses and 47 changes
between wrong answers. The comparison refits the map for the new site.
It does not isolate a location effect with the map held fixed.

For a new study, reserve unseen paraphrases and evaluate every donor
under the same receiver prompt and all label rotations. Keep evidence
visibility identical between text and latent channels. Compare with
receiver alone, an explicit text donor, a lexical control, a fixed
letter, a shuffled fit and a norm-matched placebo. Report both the
intact accuracy and the donor confusion matrix, with fit-level repeats.
Do not count the four donor interventions as independent questions.

Methodological motivation: [Tao et al.](https://arxiv.org/html/2612.03355v2)
and [Zeng et al.](https://arxiv.org/html/2612.28783v1) separate sensitivity
from utility. [Ok et al.](https://arxiv.org/html/2610.20993v1) distinguish
option changes from letter bias. The design above has no exhaustive
option permutations, so their decomposition cannot be estimated here.
