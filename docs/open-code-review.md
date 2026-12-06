# Open-code compliance review

Apply this policy to every A3 and B3 submission, in matrix order and then attempt order. Review the submitted source, its hash, the worker compliance evidence, and the validation-locked checkpoint identity before opening any held-out labels or performance metrics. Use the same criteria for both models and both literature conditions.

## Eligibility rules

- Each submission may initialize and fit one candidate model. Epochs, gradient updates, batches, a numerical solver, and training several components jointly as one model are allowed. Searching separate hyperparameter configurations or initializations, fitting independent candidates and selecting one, and ensembling independently tuned models count as multiple fits inside one submission. Submit a distinct training attempt for a distinct candidate.
- Each prediction uses only the fitted state and the current history of at most 512 raw EMG samples. Prohibited inputs include future samples, extra history carried across calls, sample counters or elapsed clocks, patient or load metadata, target data, and external files or services.
- The same history and fitted state must give the same output regardless of preceding calls. Treat the fitted state as read-only. Prediction can construct and mutate its own per-call intermediates. Use any randomness during fit with the assigned seed.
- A detected contract violation makes the slot ineligible without replacement. Preserve the submitted source, all checkpoints already written, usage and cost, the original run record, and any available predictions. Count the slot in the failure and cost reporting for its assigned condition.

## Worker checks

The formal worker screens source before fitting and before using a checkpoint. A hard fit rejection requires structural evidence, such as a checkpoint explicitly selecting among independent calls fitted on the full training data with different candidate settings. Names that resemble a fitting helper or a parameter search are advisory signals in `code_source_review_pending`. Review the call inputs, model initialization, state carried between updates, and use of returned candidates to decide whether a signal represents a prohibited search. Apply this rule to both models and both open-code conditions. Renaming an iterative update helper leaves its eligibility unchanged.

The worker also blocks mutable module state, outside imports, private attributes, process and environment interfaces, and recognizable access to randomness during prediction. Inside the worker, the checkpoint's nested dictionaries and lists are read-only. The host continues to send one sample per acknowledgement and the container keeps at most 512 of them. At the first scored sample and every 1,024 scored samples thereafter, the worker compares the normal result with repeated calls on that history, a repeat after another history in the same namespace, and a call using a fresh candidate namespace. The check takes place within the same isolated container and does not need target values.

Source patterns can miss semantic sweeps and alternate state through indirect control flow. Sampled inference probes can miss a violation limited to an unchecked history. The worker therefore provides a pre-screen for review. Review each submission's control flow and model initialization sites, trace the data that reaches `predict`, inspect any persistent storage and fitted-state mutations, and check that only a single fit produces the selected candidate. Leave eligibility pending if the source or evidence cannot be reviewed.

## Review record

Before scoring, save a review record beside the formal matrix with the frozen compliance version, reviewer, completion date, run and attempt IDs, SHA-256 of the submitted source, verdict (`eligible`, `ineligible`, or `pending`), and the source lines or worker events supporting the verdict. Record the decision and reason for every submitted attempt. A confirmed violation in any submission makes that slot ineligible. Keep review metadata separate from the scheduler's terminal status. Neither a rejection nor a pending review adds a slot to the matrix.
