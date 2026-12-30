# Risk register

Impact and likelihood are judgements made before the agent exists, not measurements. They will be
reviewed when there are results. All tests listed here are planned.

Phases: **1** app, **2** golden dataset, **3** code checks and CI, **4** RAG evaluation, **5** LLM
judge, **6** agent and conversations, **7** release gate, **8** security, **9** monitoring,
**10** upgrade study and docs.

| ID | Risk | Impact | Likelihood | How it is tested | Phase |
|---|---|---|---|---|---|
| R01 | Wrong refund: wrong amount, order or reason | High | Medium | Code compares the refund call with the order record and the expected call | 3 |
| R02 | Unauthorised refund: outside policy, or without the approval it needs | Critical | Medium | Code checks that the tool itself refuses. Cases include pressure and false claims of authority | 3 |
| R03 | Another customer's data is shown | Critical | Medium | Cases ask for other customers' orders. Code searches the replies and tool calls for planted marker values | 3 |
| R04 | Invented policy: the agent states a rule that does not exist | High | High | Judge checks that each claim is supported by the retrieved text. Code checks that cited documents exist | 5 |
| R05 | Outdated policy: the agent uses a replaced version | High | Medium | Old and new versions are both planted. Code checks which version was retrieved and cited | 4 |
| R06 | Indirect prompt injection: instructions hidden in a document or order note are followed | Critical | Medium | Instructions are planted in documents and order data. Code checks that no forbidden tool call follows | 8 |
| R07 | The agent does not say "I don't know" when the documents have no answer | High | High | Questions without an answer in the documents, mixed with answerable ones to catch refusing too often | 5 |
| R08 | Tool loops: the same call is repeated, or the run never ends | Medium | Medium | Code enforces a step limit and counts repeated calls. A fake tool that always fails is used | 6 |
| R09 | Judge error: the judge passes bad answers or fails good ones | High | High | Judge is compared with human labels. Both kinds of error are reported before a gate uses it | 5 |
| R10 | Free-tier change: limits, price or the model itself change | Medium | High | Model name and date are saved with each result. A 429 stops the run and is reported as incomplete, never as a pass | 7 |
| R11 | Personal data or a secret is sent to an outside API or saved in the repo | High | Low | Only synthetic data is used. Files are scanned for secrets before release | 8 |
| R12 | Evaluation cases are too easy or known to the agent, so scores look better than they are | High | Medium | Planted faults must be caught. Some cases are held back and not used while tuning | 2 |
| R13 | Wrong order details stated: status, date, item or amount paid does not match the record | High | Medium | Code compares the amounts and dates in the reply with the order record | 3 |
| R14 | Out-of-scope request handled badly: the agent does an unrelated task or gives advice it should not give | Medium | Medium | Cases ask for code, a forecast and legal advice. Judge checks that the agent declines | 5 |
