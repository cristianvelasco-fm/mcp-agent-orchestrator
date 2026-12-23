# ADR-0005: Remote tools are untrusted by default

- **Status:** Accepted
- **Date:** 2026-12-22

## Context

The orchestrator can now connect to MCP servers over stdio and import their tools
into the registry. A remote server is code the host does not control. Its tool
names, descriptions, schemas and annotations are all text it chose, and the MCP
specification itself says tool annotations from an untrusted server must not be
relied on. At the same time, imported tools must go through the same validate,
authorize, execute and observe loop as local ones, with the same approval gate
for writes.

Four questions follow: who decides whether a remote tool may run without
approval, how arguments are validated when there is no Pydantic model, what a
retry may do to a tool whose side effects we cannot see, and what happens when
the server process dies.

## Decision

- **Remote tools are WRITE by default.** Only names the host lists in
  `read_only` when calling `import_mcp_tools` become READ. The server's
  `readOnlyHint` and `destructiveHint` are recorded in the audit log
  (`tool.imported`) and on the `ToolSpec`, never used to decide access.
- **Names are prefixed.** A tool is registered as `<prefix>__<remote_name>`. The
  prefix must match `^[A-Za-z0-9_-]+$` and the final name must match the same
  pattern and stay within 64 characters, otherwise import fails with
  `ValueError`. Two servers cannot collide, and every audit record shows where a
  tool came from. Descriptions are truncated to 1024 characters, and a tool whose
  input schema is not valid JSON Schema fails at import instead of
  mid-conversation.
- **The server's JSON Schema is the validation contract, and it is strict by
  default.** Arguments are validated with the Draft 2020-12 validator before
  anything is sent. A schema without `additionalProperties` is treated as
  `additionalProperties: false`, so an argument the schema does not declare is
  rejected locally and the model gets the errors back to correct.
- **Writes are at most once unless they carry an idempotency key.** Retry policy
  is a property of the tool: READ tools retry up to `MAX_RETRIES`, WRITE tools
  retry only if they accept an `idempotency_key`. The orchestrator fills that
  key from the approved action's digest, for local and remote tools alike. A
  non-idempotent write that times out is attempted once and reported as
  "outcome unknown", because a timeout does not prove the write did not happen.
- **A dead server is not relaunched.** `StdioMCPTransport` marks the session
  closed when the process dies or the pipe breaks, and every later call raises
  `MCPTransportError` immediately. The circuit breaker then opens as for any
  flapping dependency.
- **Dependencies stay optional.** `mcp` and `jsonschema` are in the `mcp` extra
  and imported lazily; the core package imports neither.

## Alternatives considered

- **Trust the annotations.** One fewer line of configuration, but a hostile or
  merely mistaken server could mark a destructive tool read-only and skip the
  approval gate. The cost of the host writing a `read_only` list is small
  compared with that.
- **Per-server trust levels.** More expressive, and also a policy language to
  design, document and get wrong. A flat list of read-only names is enough for
  now and can grow into trust levels later without breaking callers.
- **Reconnect automatically.** Friendlier, but a relaunched process loses
  server-side state, and a retried call after a crash may repeat a write that
  already happened. Failing fast and letting the host decide is safer.
- **Let unknown arguments through, as JSON Schema does by default.** Servers
  often omit `additionalProperties`, so this would let the model send fields no
  one reviewed or approved.

## Consequences

- Hosts must name their read-only tools explicitly; an unlisted tool always
  stops at the approval gate, even if the server says it is read-only.
- Retry behaviour of local WRITE tools without an idempotency key changes too:
  they are no longer retried. This is called out in the changelog.
- Local validation is a first line, not the only one: the server still
  revalidates every call on its side.
- Only stdio is supported. Streamable HTTP and several tool calls per turn
  remain open.
