# Paper notes: graph models, investigation and graph explainability (Liston)

All data is synthetic. Numbers come from results/modules/graph/ and docs/experiments/graph/. The test split was not used.

## Graph models and investigation

The tabular model decides first. Only escalated transactions are queued for graph investigation, which runs in the background and never changes the stored decision. For each one, a small account graph is built from transactions strictly earlier than the one being checked, with limits on hops, accounts and edges.

The graph model is a two-layer GraphSAGE encoder followed by an edge classifier. It is packaged as a bundle with its weights, feature names, scaling values and a parity fixture, and it can be swapped by configuration.

We report two versions.

| Version | How it was evaluated | Validation PR-AUC |
|---|---|---|
| v0-baseline-weak | All validation rows, account totals from the training graph | 0.104 |
| v1-local | Reweighted sample of validation rows, features from local subgraphs | 0.206 (estimated) |

The two figures are not an exact like-for-like comparison. Both are far below the tabular models. We did not run the ablations needed to say which change caused the difference.

**Hybrid experiment (H1).** We added three graph statistics (loop count, flow-through and subgraph size) to the tabular features and compared on the same sampled rows with three seeds. Estimated validation PR-AUC rose from 0.429 to 0.478, and the graph arm was higher for every seed. Which statistic matters was not tested.

**Cost.** Measured on one PC, outside the live system, over 500 events: building a subgraph took 0.87 ms at the median and 2.99 ms at the 95th percentile. Scoring on CPU took 1.82 ms and 2.97 ms.

## Graph explainability

Each investigation reports the patterns found (loops, fan-in, fan-out and pass-through) and the transfers involved. These are rule-based descriptions of the subgraph. They do not show how much each edge changed the model score, and they are not proof of wrongdoing.

**Flagging on a generator sample.** On a Styx sample of 10,365 transactions and 2,564 accounts, 41 accounts were flagged. Precision was 0.659 and recall 0.237, where 4.4% of all accounts belonged to an injected scenario. The rules were not tuned on this sample. The sample was analysed after the fact, not live, and it is small.

## Limitations

- Validation was used to choose the best epoch and to stop training, so scores may be optimistic.
- v1-local and H1 use sampled negatives, and v1-local has one seed. Its validation score varied a lot between epochs.
- Loop detection does not check that transfers happened in time order.
- Amounts in different currencies are added without conversion in some statistics.
- The explanations were not evaluated with analysts.
