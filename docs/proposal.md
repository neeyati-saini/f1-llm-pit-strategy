# Project Proposal: Can LLMs Be Trusted as F1 Strategy Advisors?

## Problem Statement

Formula 1 race strategy depends on reading live telemetry quickly enough to decide when to pit
and which tires to fit. Better reads mean better finishes, which is why teams keep looking for
faster ways to analyze it.

However, the newest tools are also the hardest to trust. Reinforcement learning and generative
models can suggest pit windows quickly, but they tend to work as black boxes, and an engineer
has seconds to decide whether to believe one. Large language models add another problem:
they are built for fluent text, not careful arithmetic, so they can explain a strategy confidently
while quoting numbers the data never contained.

This matters beyond racing. Hospitals, factories, and power grids also rely on sensor streams,
and language models are an obvious addition. If an explanation sounds right whether or not it is,
people will not catch the errors. F1 is a good testbed because the data is public and every race
gives a result to check against.

An earlier report of mine examined this tension, and this project extends it. Thomas et al. (a
peer-reviewed 2025 ACM paper) found that reinforcement learning improves pit-stop predictions
but needs surrogate decision trees before engineers will trust it. Trantopoulos and Aversa,
writing for IMD Business School in 2025, argue that pit-wall decisions need a human in the loop
and that strategy breaks down when AI output clashes with how people interpret it. Their piece
is commentary rather than a study, but it is recent and written by business school researchers.
Gruver et al. showed at NeurIPS 2023 that LLMs can forecast numerical time series without
training, though GPT-4 can do worse than GPT-3 because of how it tokenizes numbers. Their
work is not about motorsport. Recent preprints check whether the numbers in LLM-written F1 strategy explanations are
supported by the data (Santillana, 2026a, 2026b), but none tests whether those cited factors
actually drive the recommendation, or whether structured inputs change that.

My question is whether structured, physics-informed inputs make an LLM's pit-stop
recommendations more accurate and more verifiable than raw data does. The goal of this work
is to develop and evaluate a generative AI workflow that recommends pit-stop strategy, and to
improve it through repeated experimentation. Using Python and the free, public FastF1 library, I
will backtest on five to ten past races and compare three setups: a physics-based lap-time
model with no LLM, an LLM given raw lap data, and an LLM given structured summaries plus
the model's output. I will score each on how close its pit lap is to the hindsight-best one, its
consistency across repeated runs, and whether its explanations cite numbers that appear in the
data. A Streamlit app will show the results. I will draw on data science, systems engineering,
and research on trust in AI.

## Added after the proposal

**Faithfulness test:** perturb the input a recommendation's explanation relies on (tire
degradation, pit loss) and check whether the recommendation changes the way the physics says
it should, with a placebo perturbation as a control. Motivated by Turpin et al. (2023).

## References

Gruver, Nate, et al. "Large Language Models Are Zero-Shot Time Series Forecasters."
Advances in Neural Information Processing Systems (NeurIPS 2023), 2023,
arxiv.org/abs/2310.07820.

Matton, Katie, et al. "Walk the Talk? Measuring the Faithfulness of Large Language Model
Explanations." ICLR 2025, arXiv:2504.14150.

Santillana, Juan S. "Pitwall: Faithful Natural-Language Race-Strategy Briefings from a
Calibrated Real-Time Monte Carlo Engine." arXiv:2607.06495, 2026.

Santillana, Juan S. "Precision Is Not Faithfulness: Coverage-Aware Evaluation of Grounded
Generation with a Complete Oracle." arXiv:2606.09376, 2026.

Siegel, Noah Y., et al. "The Probabilities Also Matter: A More Faithful Metric for
Faithfulness of Free-Text Explanations in Large Language Models." arXiv:2404.03189, 2024.

Thomas, Devin, et al. "Explainable Reinforcement Learning for Formula One Race Strategy."
Proceedings of the 40th ACM/SIGAPP Symposium on Applied Computing (SAC '25),
Association for Computing Machinery, 2025, pp. 1–9, https://doi.org/10.1145/3672608.3707766.

Trantopoulos, Konstantinos, and Paolo Aversa. "F1's Human-AI Edge: Lessons for Every
Industry." I by IMD, IMD Business School, 25 July 2025,
www.imd.org/ibyimd/artificial-intelligence/f1s-human-ai-edge-lessons-for-every-industry/.

Turpin, Miles, et al. "Language Models Don't Always Say What They Think: Unfaithful
Explanations in Chain-of-Thought Prompting." Advances in Neural Information Processing
Systems (NeurIPS 2023), 2023, arxiv.org/abs/2305.04388.

Vasile. "F1 Pit-Stop Strategy: When Should a Driver Pit?" GitHub repository,
github.com/Vlvasile/f1-pit-strategy (practitioner work, not peer-reviewed).
