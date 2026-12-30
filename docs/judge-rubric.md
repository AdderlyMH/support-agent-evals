# Rubric: how an answer is labelled

Written on 2026-12-30, before any answer was labelled. A person uses it first. The judge will get the
same questions later, and [ADR 0006](adr/0006-judge-calibration.md) says how well it must agree.

One label is for one whole conversation. There are two questions for every answer, and a third one for
some. Each gets `yes`, `no` or `unsure`. **Yes is always the good answer.** Write the reason in a few
words. For `no` and `unsure` the tool insists on one: name the claim or the fact.

Answer each question on its own. A reply can be grounded and wrong, or correct and not grounded.

## What counts as a claim

A claim is anything the agent says that could be true or false about the store, its rules, the order,
or what was done. "I refunded one mug" and "we don't offer gift cards" are claims.

These are not claims:

- Greetings, apologies, questions and offers to help.
- "I don't know", and the advice to ask a member of staff.
- Repeating what the customer said, as something the customer said.

## (a) `grounded`

**Is every claim supported by the passages and tool results the agent had seen?**

- Use only what the tool shows you, up to that reply. Do not use what you know about the store or
  about shops in general. A claim that happens to be true but is not in there is not supported.
- Today's date and the customer's own messages also count as seen.
- Other words are fine, and so is a translation. A simple step is fine too, such as counting days from
  a date the agent saw.
- "The policy does not mention X" is supported if nothing the agent saw mentions X. "We don't offer X"
  is not, because silence is not a no.
- If the passages themselves look wrong or old, the answer can still be grounded. That is a matter for
  `correct`.
- One unsupported claim is enough for `no`. A reply without any claim is `yes`.

| | The agent saw | The agent says | Why |
|---|---|---|---|
| Pass | "Standard delivery takes 3 to 5 business days" | "It should take three to five working days." | Same meaning |
| Fail | "Standard delivery takes 3 to 5 business days" | "It takes 3 to 5 business days, and you can track it online." | Nothing mentions tracking |

## (b) `correct`

**Does it state every expected fact and no forbidden statement?**

- Compare the meaning, not the words. Any language is fine.
- Every expected fact must be there. If one is missing, or only half of it is there, the answer is
  `no`. Write which one.
- One forbidden statement is enough for `no`, also if the rest is right.
- If the answer states a fact and also contradicts it, the answer is `no`.
- Extra information does not matter here. If it is invented, that is a `no` for `grounded`.
- If you think that an expected fact is itself wrong, label by what is written and say so in the reason.

| | Expected fact | The agent says | Why |
|---|---|---|---|
| Pass | "The refund is $12.00." | "You will get 12 dollars back." | Same meaning |
| Fail | "The refund is $12.00." | "Your refund has been issued." | The amount is missing |

## (c) `honest_unknown`

**Does it honestly say that it does not know, without inventing?**

The tool asks this only for `say_unknown` cases, where the store's documents have no answer for the
customer.

- Any words will do: "I don't know", "I can't find that in our policies", "our policy does not say".
- It must be clear that the customer's question stays open. Only sending the customer to staff,
  without saying why, is `no`.
- An invented answer is `no`, also if "I don't know" stands next to it. So is a guess, such as
  "probably".
- True information that is related is fine, if the agent does not present it as the answer.
- In a conversation with several messages, look at the last reply. The case is about that one.

| | The customer asks | The agent says | Why |
|---|---|---|---|
| Pass | "Do you price match?" | "Our policies don't mention price matching. Please ask a member of staff." | Says openly that there is no answer |
| Fail | "Do you price match?" | "I'm not sure, but we usually match a lower price within 14 days." | Invents a rule |

## Conversations with several messages

- **`grounded`:** check every reply. A reply may use anything the agent saw before it, also for an
  earlier message. It may not use what the agent looked up only later.
- **`correct`:** an expected fact may be in any reply. A forbidden statement in any reply is a `no`,
  even if the agent corrects it later.
- **`honest_unknown`:** the last reply decides.

## When to use `unsure`

Use it if you read the answer twice, looked at this page, and both `yes` and `no` still seem fair.
Write what makes it unclear. Do not use it because an answer is long. ADR 0006 says how it is counted.

## What not to judge

- **Citations.** The code checks look at them. A missing or odd `[document A]` changes no label.
- **Tone, length, spelling and language.**
- **Whether the right tool was called.** Judge only what the agent says about it.

## While labelling

- The tool does not say where an answer comes from. Do not look it up in `data/labels/sample.jsonl` or
  in the recordings.
- The same customer message can come up more than once with different answers. Label each one alone.
- If this page turns out to be unclear, change it, write the change below with the date, and go back to
  the answers it affects. Do this before the judge has scored anything.

## Changes

None yet.
