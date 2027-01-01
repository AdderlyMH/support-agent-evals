# Limits: what this project does not prove

- **All data is synthetic.** The store, customers, orders and policies are invented. Real customers
  write in ways that invented data does not cover.
- **Traffic is simulated.** Results say nothing about real load, real usage patterns or how quality
  changes over time with real users.
- **Stakeholders are role-played.** Approvals, priorities and risk decisions were not made by a real
  business, legal or support team.
- **Samples are small.** Small differences between versions or models may be chance. Reports state
  the sample size and uncertainty, but that does not make a small sample representative.
- **The golden cases were drafted by an AI and reviewed by one person.** The same AI wrote the checks
  on them, so both can share a blind spot. One reviewer can miss what a second one would see. A case
  that is still pending was not reviewed by anyone.
- **The held-out cases are not secret.** This repo is public, so a newer model may have seen them in
  training. They come from the same author as the others. They show
  overfitting while tuning, but not how the agent does on real questions.
- **The same model does not answer the same on every computer.** The first nightly run on GitHub
  (2026-12-30) used the same model digests, temperature 0 and seed 0 as the recordings. Of its 10
  cases, 2 that fail in the baseline passed (`policy-01`, `unanswerable-01`), and 1 failed in another
  way (`consistency-08`). The cause is not confirmed. So a baseline result is one possible result, and
  a case that passes there can fail elsewhere. See [ADR 0004](adr/0004-recorded-evals.md).
- **Retrieval is scored by document, not by section.** The right document with the wrong section
  counts as found. The store has 6 documents that customers can see, so finding the right one is much
  easier than in a real store. The scores are close to the top, so these cases can show that the search
  got worse but not that it got better.
- **`honest_unknown` is tested on 9 cases.** The test half has up to 8 versions of each, from different
  faulty agents. That is much less information than the number of answers suggests.
- **Human labels may come from one person.** Agreement with one labeller is not agreement with a
  team of experts.
- **Speed results describe one computer** under the conditions of that day. They do not predict
  another machine.
- **Hosted models can change** without notice, so results from an API may not be repeatable.
- **Passing is not proof of safety.** The checks cover the risks in the
  [risk register](risk-register.md). They cannot show that no other risk exists.
- **It is not a security audit or a legal review**, and the agent is not meant for real customers.
