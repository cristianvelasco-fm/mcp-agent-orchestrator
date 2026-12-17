# Examples

## `approval_flow.py`

A self-contained walkthrough of the safety model. A scripted model stands in for a
real provider, so it is deterministic and needs no credentials. All data is synthetic.

1. A READ tool runs directly and the model answers from its result.
2. Invalid arguments never execute; the errors go back to the model, which corrects them.
3. A WRITE tool stops at the approval gate and returns a pending action with its digest.
4. Altering the pending action after review is rejected (`pending_action_tampered`).
5. A token approved for one action cannot run another (`approval_does_not_match_action`).
6. A human approves, and exactly that action runs once, without a model call.
7. Replaying the token is refused; re-approving the same action returns the same order.
8. The audit trail lists every decision for the session.

Run it from the repository root:

```bash
pip install -e .          # optional: the script also works from a plain checkout
python examples/approval_flow.py
python examples/approval_flow.py --pace 1.5   # pause between scenes
```

Colors are disabled when `NO_COLOR` is set or output is not a terminal. The exit code
is non-zero if any scene produces an unexpected outcome.
