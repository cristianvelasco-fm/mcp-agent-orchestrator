# Security Policy

## Supported versions

| Version | Supported |
|---------|-----------|
| 0.1.x   | Yes       |
| < 0.1   | No        |

## Reporting a vulnerability

Please do not open a public issue for security problems. Report them privately
through GitHub Security Advisories: open the **Security** tab of this
repository and choose **Report a vulnerability**.

Include a description, the affected version, and a minimal reproduction if you
have one.

## Response expectations

- Acknowledgement within 5 business days.
- An initial assessment within 10 business days.
- Fixes for confirmed issues are released as a patch version and credited in the
  advisory unless you prefer otherwise.

## Scope

In scope:

- Guardrail bypasses (allowlist, rate limit, read/write separation).
- Approval-token issues (reuse, forgery, binding to the wrong action, expiry
  not enforced, tampering with a pending action).
- Injection paths that let retrieved or tool-provided content alter execution
  policy.
- Information leaks through error handling or the audit log.

Out of scope:

- Vulnerabilities in third-party dependencies (report them upstream).
- Issues that require a host application to deliberately disable the guardrails.
- Missing features listed under "Known limitations" in the README.
