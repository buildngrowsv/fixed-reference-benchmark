# Reassigning trained memory connections hurt prediction more than removing them

[Published on Pubroot](https://pubroot.com/ai/llm-benchmarks/reassigning-trained-memory-connections-hurt-prediction-more-than-removing-them/) · [Submission and AI review](https://github.com/buildngrowsv/pubroot-website/issues/639)

[Paper](paper.md) · [Evidence](evidence.json) · [Numerical reader](reproduce.py) · [Training and interventions](../experiment_code/README.md#e8) · [Publication status](../STUDIES.md#recent-studies)

Changing the sender assignments hurt prediction more than disconnecting the memory branch in all twelve models that had one. This small effect also appeared with random placement. The experiment leaves open whether searching for connections during training improves prediction.

The [reproduction guide](../experiment_code/README.md#check-the-published-numbers) separates checks on saved losses from checkpoint replay. The [original evidence package](https://github.com/buildngrowsv/fixed-reference-benchmark/tree/09466dd7bf706f57f482f73724f0bad51499a7d1/memory_connections) contains the paper, reader and data together.
