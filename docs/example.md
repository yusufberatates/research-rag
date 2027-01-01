# The example question in detail

Notes on the recorded example in the
[README](../README.md#a-real-question-step-by-step). The full record is in
[`examples/query_trace.json`](examples/query_trace.json).

![The recorded example, step by step](images/query_trace.svg)

**What went wrong in A.** The model chose the right main field but the wrong final topic,
"superconducting circuits". That topic holds three papers and none is about Rydberg sensors.
With the earlier ranking all three entered the list, one of them in first place. Now the
search of the whole corpus counts double, and they no longer make the top 8. The wrong turn
itself still happens.

**What to check in B.** The route behind the answer was not recorded, so this trace cannot
show whether it took the same wrong turn. The answer is shown exactly as the model wrote
it. Checked against the papers, it has two slips: "compact and portable" comes from source
[5], not [1], and reference waves offset in frequency are used in [1] to measure amplitude
and phase, not AM and FM. Treat an answer as a guide to the cited papers and check claims
there.
