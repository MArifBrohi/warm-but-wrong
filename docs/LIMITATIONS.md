# Limits and diagnostics

- The SPT repeat changes mitigation optimization seed with the same data, head set and unmitigated comparison arms. C3 includes no mitigation in Llama.
- E starts from a supplied correct answer and is Qwen-selected. Repeated switching starts from a generated answer with a different item eligibility rule. Neither protocol measures acceptance of valid evidence after adapting an initially wrong answer.
- Ordinary-reply adaptation increased adoption under the tested recipe. It uses a selected corpus and different supervised exposure. The cold comparison is limited to one reference and one persona seed.
- D-14 direct context-versus-neutral tests were not run. The observed LoRA interaction does not establish equivalence. Guards change which items the estimate describes.
- Stored SPT endpoints showed zero changes among 278,921,216 masked-out Q/O weights per endpoint. Unselected, trainable Q-bias coordinates changed in 814 of 38,912 for S0 and 810 of 38,912 for S′0. This comparison does not identify a behavioral mechanism or sub-precision optimizer changes.
- The two later Qwen persona merge diagnostics produced directional coefficients of 0.78217 and 0.75027. These are projections of the realized onto the intended update. The warm diagnostic matched 3 of 50 generations exactly. The merged mitigation L0 is a separate, evaluated starting checkpoint.
