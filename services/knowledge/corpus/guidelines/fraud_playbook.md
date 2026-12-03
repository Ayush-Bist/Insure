---
title: Fraud screening playbook (internal)
audience: admin
---
## Fraud score
The claims service computes a transparent rule-based score from 0 to 1. Signals: incident within 30 days of policy start (+0.30), claim above 80% of the coverage limit (+0.35) or above 50% (+0.15), two or more claims by the customer in 12 months (+0.25), round-number amounts of 5,000 or more (+0.10).

## How to act on the score
Below 0.3: standard handling. 0.3 to 0.5: verify documents carefully. 0.5 and above: route to the special investigations unit, require a second reviewer, and never approve on the day of submission. A score is a triage signal, not proof of fraud: never reject a claim solely because of the score, and never mention the fraud score to the customer.
